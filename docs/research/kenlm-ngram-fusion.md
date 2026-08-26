# KenLM n-gram shallow fusion for the in-process Typhoon decode loop

> Confidence tags follow the convention set in `docs/research/pure-rust-asr-feasibility.md`:
> **confirmed** (read directly from a primary source), **inferred** (a reasonable
> conclusion from primary-source evidence, not stated outright), **could not verify**
> (searched and not found).

Research date: 2026-08-26. Package versions, model file sizes, and repo activity are
snapshots as of that date and will drift.

Scope: whether/how to wire KenLM (or an alternative) n-gram shallow fusion into
`src/asr/decode.rs`'s hand-written greedy transducer decode loop, prompted by two paired
n-gram models on Hugging Face: `typhoon-ai/typhoon-asr-streaming-115m-ngram` and
`typhoon-ai/typhoon-asr-streaming-nemotron-0.6b-ngram`.

---

## Q1. Where would an LM score hook into `src/asr/decode.rs` today?

`greedy_decode` (`src/asr/decode.rs:20-53`) is a single-hypothesis greedy loop: for each
encoder frame `t`, it repeatedly calls the injected `joint_step` closure with the last
emitted token and the decoder's `(h, c)` state, takes `argmax` of the returned per-frame
logits, and either emits that token (continuing the inner loop, up to
`MAX_SYMBOLS_PER_STEP = 10`) or breaks to the next frame on a blank
(`src/asr/decode.rs:32-51`). The only place a score is ever consulted is:

```rust
// src/asr/decode.rs:38-44
let (logits_all_frames, new_h, new_c) = joint_step(last_token, &h, &c)?;
let frame_logits = &logits_all_frames[t * vocab_plus_blank..(t + 1) * vocab_plus_blank];
let (k, _v) = argmax(frame_logits);

if k as i64 == BLANK_INDEX {
    break;
}
```

Shallow fusion would need to intervene **exactly here**: before `argmax(frame_logits)`
is taken, add an LM log-prob (scaled by an `alpha` weight) to every non-blank entry of
`frame_logits`, then argmax the combined vector instead. That requires two new pieces of
state threaded through the loop that don't exist today:

1. **An LM query object with per-hypothesis state** — KenLM's own query API is stateful
   (see Q3): scoring token `w` given a `State` returns both a log-prob and a new `State`
   for the next query. The greedy loop already carries exactly one hypothesis (`h`, `c`,
   `last_token`), so this is a straightforward third piece of parallel state (`lm_state:
   State`) that only advances when a **non-blank** token is actually emitted — mirroring
   how `h`/`c` only update on non-blank (`src/asr/decode.rs:46-48`).
2. **A way to score every vocabulary entry, not just the emitted one** — `argmax` must
   run over `vocab+blank`-many combined scores, so the LM has to be queried (or its
   log-probs looked up) for every candidate subword id in the vocab at each decode
   sub-step, not just the one eventually chosen. This is the computational cost shallow
   fusion actually adds (see Q3): one LM state transition **per hypothesis per decode
   step**, but the log-prob lookup itself is over the full vocab if done naively, or is
   restricted to the (typically much smaller) set of children reachable from the current
   LM trie state if done efficiently.

Structurally, `joint_step`'s existing shape (`&mut FnMut(i64, &[f32], &[f32]) ->
Result<(Vec<f32>, Vec<f32>, Vec<f32>)>`, `src/asr/decode.rs:18`) has no slot for this: it
returns raw joint-network logits with no knowledge of an LM. The fusion arithmetic itself
(`logits[k] += alpha * lm_logprob(k)`) would live in `greedy_decode` between the
`joint_step` call and the `argmax` call, but the LM-query object would need to be a
second closure/trait object injected the same way `joint_step` is — this file is
explicitly written as "a pure module: the joint-step is injected as a closure so this
has no dependency on `ort`/onnx directly" (`src/asr/decode.rs:9-10`); an LM step would
need the same treatment to keep `decode.rs` free of a direct KenLM dependency.

`src/asr/mod.rs:141-176` (`TyphoonAsr::run_decode`) is the call site that would construct
and inject that second closure, alongside the existing `joint_step` — confirmed by
reading the file directly.

---

## Q2. What do the two paired HF n-gram models actually ship?

Read directly from both model cards via the Hugging Face Hub filesystem — confirmed:

- **`typhoon-ai/typhoon-asr-streaming-115m-ngram`** ships `ngram_4gram_bpe2048.arpa`
  (~2.7 GB), described as "KenLM 4-gram over sub-word tokens (2048 Thai BPE)." This is a
  genuine **KenLM ARPA text file** — a real KenLM tool (`build_binary`) or any
  ARPA-format reader can consume it directly.
  — [huggingface.co/typhoon-ai/typhoon-asr-streaming-115m-ngram](https://huggingface.co/typhoon-ai/typhoon-asr-streaming-115m-ngram)
- **`typhoon-ai/typhoon-asr-streaming-nemotron-0.6b-ngram`** ships `ngram_4gram_agg.nemo`
  (~2.4 GB), and its README states explicitly: *"File: `ngram_4gram_agg.nemo` (~2.4 GB,
  NeMo `NGramGPULanguageModel` binary). It ships as a `.nemo` binary rather than ARPA
  because the 15k aggregate vocabulary corrupts the ARPA `chr()` token encoding — the
  binary is offset-independent and is the supported artifact."* This is **not** a KenLM
  binary and **not** ARPA — it is a NeMo-proprietary serialization of NVIDIA's
  `NGramGPULanguageModel` class, a GPU-oriented n-gram structure documented at
  [NeMo's NGPU-LM guide](https://docs.nvidia.com/nemo-framework/user-guide/latest/nemotoolkit/asr/asr_customization/ngpulm_language_modeling_and_customization.html),
  which states NGPU-LM "is built using .ARPA files generated by the KenLM library" and
  optionally converted "to the .nemo format" for faster GPU loading — i.e. the `.nemo`
  file is a NeMo/GPU-specific compiled artifact **downstream of** an ARPA source, not a
  format any KenLM binding or generic ARPA parser can read.
  — [huggingface.co/typhoon-ai/typhoon-asr-streaming-nemotron-0.6b-ngram](https://huggingface.co/typhoon-ai/typhoon-asr-streaming-nemotron-0.6b-ngram)

Both model cards, and the upstream project's `docs/SHALLOW_FUSION.md`
(`warit-s/typhoon-asr-streaming`, fetched from GitHub — confirmed), point at the same
usage pattern: set `ngram_lm_model` and `ngram_lm_alpha` in NeMo's decoding config and
call `model.change_decoding_strategy(...)`. Both are explicitly **tokenizer-locked** to
their paired acoustic model (README text, both repos) — a consequence of scoring at the
subword-token level (Q4), not the word level.

**Practical consequence for this repo:** only the 115M model's `.arpa` file is usable
outside NeMo/GPU tooling at all. The 0.6B/nemotron pairing's `.nemo` binary would need to
be decoded via NeMo's own `NGramGPULanguageModel` loader (Python, GPU-oriented) or
regenerated from its ARPA source (not published) before any KenLM/Rust path could touch
it — confirmed from the model card's own wording, inferred consequence for integration.

---

## Q3. What does KenLM's own scoring model require computationally?

From KenLM's homepage and GitHub, both primary sources — confirmed:

- KenLM estimates and queries n-gram LMs with modified Kneser-Ney smoothing, ships both
  an **ARPA** (text) and a **binary** (mmap-loadable) format, and the binary format
  "convert[s] ARPA files to binary using `build_binary` for improved query performance."
  — [kheafield.com/code/kenlm](https://kheafield.com/code/kenlm/)
- The query API is **stateful**: a `State` object tracks the matched n-gram context, and
  when a query backs off to a shorter n-gram, `State` stores only the matched words
  rather than the full history — this is precisely the "hypothesis recombination"
  support decoders rely on. `FullScore` returns both a log-probability and the length of
  the n-gram actually matched. Queries are documented thread-safe (multiple readers can
  query the same loaded model concurrently). — [kheafield.com/code/kenlm](https://kheafield.com/code/kenlm/)
- Computationally, this means **one state transition + one log-prob lookup per candidate
  token per decode step** — cheap (KenLM's whole design goal is O(1)-ish trie/hash
  lookups, not a network forward pass), but it has to happen once per hypothesis (here:
  once, since decode.rs is greedy/single-hypothesis, not beam) per emitted-or-considered
  token, not once per utterance.
- Platform/build: KenLM's own README states it "Runs on Linux, OS X, Cygwin, and MinGW,"
  credits a community port to "ARM and MinGW," and builds via **CMake**, requiring
  **Boost** for anything beyond pure querying ("It's possible to compile the query-only
  code without Boost, but useful things like estimating models require Boost").
  Query-only use (which is all shallow fusion needs) does **not** require Boost — confirmed.
  — [github.com/kpu/kenlm](https://github.com/kpu/kenlm)
- KenLM has a maintained **vcpkg port** (`vcpkg install kenlm`), confirming it does build
  under the MSVC/Windows toolchain today, though the port notably disables the
  `interpolate` feature on Windows and only produces static libs (KenLM's CMake has no
  install target) — confirmed via vcpkg port metadata.
  — [vcpkg.link/ports/kenlm](https://vcpkg.link/ports/kenlm), [microsoft/vcpkg PR #13692](https://github.com/microsoft/vcpkg/pull/13692)

---

## Q4. How does NeMo itself combine the LM score with the transducer's score?

Primary sources here are thinner than for KenLM itself — NeMo's shallow-fusion
score-combination code lives inside a class (`GreedyBatchedRNNTLabelLoopingComputer`,
in `nemo/collections/asr/parts/submodules/transducer_decoding`) that the greedy-decoding
entry point only wires up and delegates to; the entry point itself
(`rnnt_greedy_decoding.py`, confirmed present at
[github.com/NVIDIA-NeMo/Speech](https://github.com/NVIDIA-NeMo/Speech/blob/main/nemo/collections/asr/parts/submodules/rnnt_greedy_decoding.py))
only shows `fusion_models` / `fusion_models_alpha` being accepted at construction time
and forwarded — the actual per-step arithmetic is in a module this research could not
fetch the source of directly (**could not verify** at the line level).

What **is** confirmed, from NVIDIA's own NeMo Framework User Guide page on NGPU-LM
fusion, is the formula and integration point in prose:

> "the output probabilities generated by the ASR model are combined with those from a
> separate, external language model" — per-step: **`final_score = acoustic_score +
> ngram_lm_alpha × lm_score`**, computed "during greedy RNN-T decoding," using "fast,
> batched queries" against the n-gram structure.
> — [NGPU-LM fusion guide](https://docs.nvidia.com/nemo-framework/user-guide/latest/nemotoolkit/asr/asr_customization/ngpulm_language_modeling_and_customization.html)

This is corroborated independently by the Typhoon-streaming project's own
`docs/SHALLOW_FUSION.md` (the doc the two HF model cards themselves point to for usage),
which gives the same additive-log-domain formula at the subword level, with support for
multiple weighted LMs plus an optional boost term:

> `score(y) = log p_AM(y | x) + Σ_i α_i · log p_LM,i(y) + β · boost(y)`
>
> Fusion "re-ranks candidates inside the streaming decoder... it cannot recover sounds
> the model never produced." Typical `ngram_lm_alpha` range: 0.3 (broad domain) – 0.7
> (tight in-domain). Reported overhead: "changes the real-time factor by < 3%."
> — [github.com/warit-s/typhoon-asr-streaming, `docs/SHALLOW_FUSION.md`](https://github.com/warit-s/typhoon-asr-streaming)

Two points matter for `decode.rs` specifically:

- **This is additive in log-space at the point of token selection**, i.e. exactly where
  `argmax(frame_logits)` runs today (Q1) — not a separate rescoring pass after the fact.
  It re-ranks the transducer's own candidates; it cannot introduce a token the joint
  network never proposed with non-negligible probability, so it's a precision/fluency
  aid, not a way to fix acoustic misrecognition — confirmed (explicit in the Typhoon doc)
  and consistent with why the metric NVIDIA reports for the paired 0.6B model is keyword
  *recall* (16.6% → 20.4%) "at neutral CER," not a raw WER/CER win.
- NeMo's production implementation is explicitly **batched and GPU-resident**
  (NGPU-LM's docs describe it as "a GPU-accelerated implementation," reference "fully
  GPU-based beam search," and give no CPU-only path) — inferred consequence: NeMo's own
  reference fusion code is not a drop-in algorithmic template for a single-hypothesis,
  CPU-only, sequential Rust loop like this repo's; the *formula* transfers directly, the
  *implementation* (batched trie traversal across many hypotheses at once) does not.

---

## Q5. Rust crate ecosystem: KenLM bindings and pure-Rust alternatives

Searched crates.io/GitHub directly — confirmed:

- **`kenlm-rs`** ([github.com/RustedBytes/kenlm-rs](https://github.com/RustedBytes/kenlm-rs))
  — bindings to a KenLM fork ("camel-kenlm"), vendors and compiles KenLM's C++ source via
  `build.rs` (its own README: "Use cmake, see BUILDING for build dependencies... mkdir -p
  build / cd build / cmake .. / make -j 4"), with optional prebuilt binaries from
  `prebuilt/<target-triple>/`. Repo shows **0 stars, 0 forks, 4 commits total** — no
  evidence of production use or active maintenance. Its README's own platform line
  ("Runs on Linux, OS X, Cygwin, and MinGW") is inherited from upstream KenLM and is not
  restated as a tested/CI'd guarantee for this specific binding crate — **could not
  verify** actual Windows CI for this crate.
- **`ctclib-kenlm-sys`** (crates.io) — explicitly scoped: "A Rust bindings of KenLM for
  ctclib crate... not a general purpose binding library." Last published **February 6,
  2022** (v0.1.0), and its own docs.rs build is recorded as **failed**
  ("docs.rs failed to build ctclib-kenlm-sys-0.1.0") — confirmed stale/unmaintained,
  and not designed to be consumed standalone.
- No actively-maintained, general-purpose, Windows-verified KenLM Rust binding exists on
  crates.io today — confirmed by absence across both searches and crate pages checked.
- **Pure-Rust n-gram alternatives** exist but don't do what's needed:
  **`tongrams`** ([lib.rs/crates/tongrams](https://lib.rs/crates/tongrams)) is pure Rust
  and cross-platform, but stores **raw frequency counts** in a Google-format n-gram
  layout, not smoothed log-probabilities in ARPA format — it would require reimplementing
  KenLM's modified Kneser-Ney interpolation on top of it to get comparable scores, and it
  hasn't been released since **January 2022**. The generic `ngram` crate on crates.io is
  just an n-gram *iterator* (turns a token stream into overlapping windows), not a
  language-model scorer, and has no ARPA/probability-lookup concept at all.
- **No pure-Rust ARPA-format LM scorer with KenLM-equivalent smoothing was found.** A
  minimal one is buildable from scratch — ARPA is a documented plain-text format (n-gram,
  log-prob, optional backoff-weight tuples per order) and a Rust implementation only
  needs to replicate KenLM's *query-time* backoff algorithm (already fully specified in
  KenLM's own docs, Q3), not its *estimation* algorithm (the Kneser-Ney training itself,
  which the shipped `.arpa` file already encodes) — this is a bounded, well-specified
  reimplementation, not open-ended research. **Inferred** feasible; **could not verify**
  that anyone has already published such a crate.

---

## Verdict

**N-gram shallow fusion is practically integrable into this codebase, but only for the
115M model, and only via a hand-rolled ARPA scorer — not via an existing, trustworthy
Rust KenLM binding, and not at all for the paired 0.6B/nemotron `.nemo` artifact.**

Reasoning, tied back to the questions above:

- The hook point in `decode.rs` is small and well-defined: an LM log-prob (scaled by
  `alpha`) needs to be added to `frame_logits` right before the `argmax` call at
  `src/asr/decode.rs:40`, and a second piece of per-hypothesis state (an LM `State`,
  paired with `last_token`/`h`/`c`) needs to advance alongside the existing decoder state
  whenever a non-blank token is emitted (`src/asr/decode.rs:46-49`). This mirrors the
  module's existing "joint-step injected as a closure" design (`src/asr/decode.rs:9-10`)
  cleanly — an `lm_step` closure of similar shape would keep `decode.rs` free of a direct
  scoring-library dependency, matching how it's already free of `ort` (Q1).
- Only `typhoon-ai/typhoon-asr-streaming-115m-ngram`'s `ngram_4gram_bpe2048.arpa` is a
  format anything outside NeMo/GPU tooling can actually read. The 0.6B/nemotron pairing's
  `.nemo` file is a NeMo-internal `NGramGPULanguageModel` serialization with no published
  ARPA source and no documented standalone reader (Q2) — it is out of scope for this
  codebase entirely unless someone extracts/regenerates an ARPA file from it inside NeMo
  first, which is Python/GPU work orthogonal to this repo's "no Python, no second
  process" architecture (per `CLAUDE.md`).
- The scoring math itself is cheap and well-specified (KenLM's stateful `FullScore`,
  Q3; NeMo's own `acoustic_score + alpha * lm_score` formula, Q4) — the actual
  integration is not algorithmically hard. The hard part is **where the scoring code
  comes from**: no maintained, Windows-verified KenLM Rust binding exists (`kenlm-rs` is
  a 4-commit, 0-star repo; `ctclib-kenlm-sys` is dead since 2022 and scoped to a
  different crate) (Q5), and pulling in KenLM itself means adding a **CMake + C++
  compiler build step with an optional Boost dependency** to a project that today builds
  as pure Rust with a prebuilt/statically-linked `ort` and no C-toolchain requirement at
  all (`Cargo.toml`, `package.ps1` both confirm no `cc`/`cmake`/`build.rs` native
  compilation exists today). KenLM does have a Windows story (MinGW support upstream,
  a maintained vcpkg port, confirmed via Q3) but "there is a way" is not "this project
  already pays that cost."

**Recommended approach if this is pursued:** don't bind KenLM. Hand-write a small,
pure-Rust ARPA-format n-gram scorer (a HashMap-backed trie keyed by subword-token id
sequences, holding `(log_prob, backoff_weight)` per n-gram order, implementing standard
ARPA backoff lookup — an algorithm fully specified by KenLM's own documented query
semantics, Q3) that loads `ngram_4gram_bpe2048.arpa` directly. This avoids the new native
build dependency entirely (ARPA is plain text; no linking, no CMake, no Boost, no
Windows-specific build story to maintain), stays inside this repo's "one process, no
external native runtime beyond `ort`" architecture, and only needs to expose a `State +
score(token) -> (log_prob, State)` API matching the shape `decode.rs`'s `joint_step`
closure already uses. It would NOT reuse the 0.6B/nemotron pairing at all (Q2).

**Packaging impact:** the 115M pairing's `.arpa` file is **~2.7 GB uncompressed** — more
than 5x the size of the *entire current* ONNX model bundle (~480 MB total per
`CLAUDE.md`). Converting it to KenLM's binary trie format (`build_binary`, Q3) or an
equivalent custom compact encoding would very likely shrink this substantially (KenLM's
whole design goal is compact binary tries vs. ARPA text), but that conversion step itself
would need either the real KenLM CLI tool (Python/C++ dev-machine tooling, analogous to
today's `service/export_onnx.py` step) or a custom binary format written alongside the
custom scorer — either way, a new asset in `package.ps1`'s bundle step and a real increase
in shipped bundle size even after compaction. There is no native-dependency risk on
Windows with the "hand-write an ARPA scorer" path specifically because it avoids linking
KenLM at all; that risk is *why* this recommendation steers away from any of the
existing Rust KenLM bindings.

**Effort estimate:** roughly comparable in shape to the original ASR decode-loop port
documented in `src/asr/decode.rs`'s own header comment (ported from a validated Python
reference, then unit-tested against synthetic joint-step behavior) — a few days for a
correct, tested ARPA parser + backoff scorer plus the `decode.rs`/`mod.rs` wiring
(new `lm_step` closure, `alpha` config knob, per-hypothesis `State` threading), plus
non-trivial additional time (untested here, no accuracy benchmark run) to tune `alpha`
and confirm on real Thai clips that fusion actually improves keyword recall in this app's
usage pattern the way NVIDIA's own 16.6%→20.4% figure suggests it might, without
regressing latency (NVIDIA reports <3% RTF overhead for their batched GPU implementation,
Q4; this repo's CPU/single-hypothesis case has not been measured and could differ).
