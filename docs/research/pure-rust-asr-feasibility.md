# Pure-Rust ASR feasibility for the Typhoon STT leg

> **Note on convention:** `docs/research/` did not exist before this file. This is the
> first entry in it, and establishes the convention: one Markdown file per research
> question set, named for the topic, written by an agent investigating primary sources
> (official docs, source repos, package registries) rather than secondary write-ups.
> Every claim below is tagged with a confidence level:
> - **confirmed** — read directly from a primary source (official docs, source code,
>   package registry metadata, a model card).
> - **inferred** — a reasonable conclusion from primary-source evidence, but not stated
>   outright by that source.
> - **could not verify** — searched and not found; noted explicitly rather than guessed.

Research date: 2026-08-24. Package versions / download counts / model card contents are
snapshots as of that date and will drift.

---

## Q1. NeMo → ONNX export for FastConformer-Transducer (RNNT), and Typhoon specifically

**NeMo's export API does support RNNT/transducer ONNX export, but only by producing
multiple separate ONNX graphs, not a single self-contained streaming model.**

- The `Exportable` mixin (`nemo/core/classes/exportable.py`) is the general export
  interface for NeMo models, supporting ONNX (`torch.onnx.export()` /
  `torch.onnx.dynamo_export()`, default opset 17) and TorchScript. It exposes
  `list_export_subnets()` / `get_export_subnet()` specifically so a model can be split
  into multiple exported pieces. — confirmed from primary source:
  [nemo/core/classes/exportable.py](https://github.com/NVIDIA/NeMo/blob/main/nemo/core/classes/exportable.py)
- NVIDIA's own NeMo Framework User Guide states this explicitly for transducers: *"Some
  models that require control flow, need to be exported in multiple parts. Typical
  examples are RNNT nets."* For RNNT, `.export()` produces **two ONNX files**: an
  encoder graph and a combined decoder+joint graph (e.g.
  `Encoder-<name>.onnx`, `Decoder-Joint-<name>.onnx`). — confirmed from primary source:
  [NeMo Framework User Guide — Exporting NeMo Models](https://docs.nvidia.com/nemo-framework/user-guide/24.09/nemotoolkit/core/export.html)
- **The greedy/beam decoding loop is not part of the exported graph** — it has to be
  reimplemented in the host runtime around the two ONNX sessions. NeMo's own reference
  implementation for this is
  [`examples/asr/export/transducer/infer_transducer_onnx.py`](https://github.com/NVIDIA-NeMo/NeMo/blob/main/examples/asr/export/transducer/infer_transducer_onnx.py),
  which drives the exported encoder/decoder-joint ONNX files through a Python class
  called `ONNXGreedyBatchedRNNTInfer` — i.e. NeMo itself ships a hand-written Python
  decode loop around the ONNX sessions rather than a single exported graph. — confirmed
  from primary source (script content).
- Independent confirmation that this split is fiddly in practice, not just a docs
  formality: a user on the k2-fsa/sherpa-onnx tracker exporting a NeMo FastConformer
  RNNT model got three files (`encoder-model.onnx` 456.7 MB, `decoder_joint-model.onnx`
  21.3 MB, `tokens.txt`) but hit a separate failure extracting the tokenizer vocabulary
  (`'RNNTDecoder' object has no attribute 'vocabulary'`), and was still unsure how to
  wire the exported pieces into a *streaming* server afterward. — confirmed from primary
  source: [k2-fsa/sherpa-onnx issue #790](https://github.com/k2-fsa/sherpa-onnx/issues/790)
- sherpa-onnx's own official NeMo export docs currently document this end-to-end
  pipeline **only for CTC models** (`EncDecCTCModelBPE.from_pretrained(...).export(...)`
  plus a metadata/quantization/vocab-extraction pass) — confirmed from primary source:
  [How to export NeMo CTC models to sherpa-onnx](https://k2-fsa.github.io/sherpa/onnx/pretrained_models/offline-ctc/nemo/how-to-export.html).
  Their published **transducer** model catalogue (Parakeet TDT, GigaAM) covers
  English/European-languages/Russian and is explicitly **non-streaming** for at least
  the flagship model (*"only the non-streaming mode is supported by this ONNX
  model"*) — confirmed from primary source:
  [NeMo transducer-based Models — sherpa-onnx](https://k2-fsa.github.io/sherpa/onnx/pretrained_models/offline-transducer/nemo-transducer-models.html).
  No Thai model appears in that catalogue, and no streaming/cache-aware NeMo transducer
  export is documented there. — confirmed (absence noted directly in the page).

### Typhoon (`typhoon-ai/typhoon-asr-realtime`) specifically

- The Hugging Face model card confirms the architecture is NVIDIA's FastConformer
  Transducer, 114M parameters, trained on 10,000 hours of Thai audio, CC-BY-4.0,
  reporting CER 0.0984 and RTFx 4097 (claimed 15–19× faster throughput than Whisper
  variants at "comparable" accuracy, no side-by-side numeric table given). — confirmed
  from primary source: [typhoon-ai/typhoon-asr-realtime](https://huggingface.co/typhoon-ai/typhoon-asr-realtime)
  and the release blog post [Typhoon ASR Realtime release](https://opentyphoon.ai/blog/en/typhoon-asr-realtime-release)
  (architecture quote: *"Causal transducer-based design: Processes speech sequentially
  without future context"*).
- **The HF repo's file listing contains exactly `typhoon-asr-realtime.nemo` (462 MB),
  `README.md`, and `.gitattributes` — no `.onnx` file, no ONNX export script, no
  mention of ONNX anywhere in the model card.** — confirmed from primary source:
  [file listing](https://huggingface.co/typhoon-ai/typhoon-asr-realtime/tree/main).
- The `typhoon-asr` PyPI/GitHub package (`scb-10x/typhoon-asr`) depends on
  `nemo_toolkit[asr]` and its README makes no mention of ONNX or Rust anywhere. —
  confirmed from primary source: [scb-10x/typhoon-asr](https://github.com/scb-10x/typhoon-asr).
- **No evidence found** that anyone has attempted or documented an ONNX export of
  `typhoon-asr-realtime` specifically (searched HF model card/discussions, PyPI, GitHub,
  and general web search for "typhoon-asr" + "onnx"/"sherpa-onnx"). This is a genuine
  gap, not an oversight in this research — could not verify / no evidence found.

---

## Q2. Rust ONNX runtime maturity (`ort`) for a transducer decode loop

- `ort` (pykeio) is the de facto standard Rust wrapper for Microsoft ONNX Runtime.
  Per crates.io's own API data (fetched directly): **16,446,495 total downloads**,
  **6,215,427 recent (90-day) downloads**, current version `2.0.0-rc.13` (published
  2026-07-28), 43 published versions since 2022-11-26, description *"A safe Rust
  wrapper for ONNX Runtime 1.28."* — confirmed from primary source:
  [crates.io API — ort](https://crates.io/api/v1/crates/ort).
  Note the crate is still on a `-rc` (release candidate) version string for its 2.0
  line, i.e. not formally "1.0-stable" by SemVer, despite years of real-world adoption
  (997+ commits, used directly by 540+ crates per crates.io reverse-deps) — confirmed
  from primary source: [pykeio/ort GitHub](https://github.com/pykeio/ort) (commit count,
  dependent-project list) and crates.io version field above.
- Execution providers are real, individually-gated Cargo features, confirmed directly
  from the crate's published feature list (not just README prose): `cuda`, `tensorrt`,
  `directml`, `coreml`, `rocm`, `openvino`, `onednn`, `xnnpack`, `qnn`, `cann`, `nnapi`,
  `tvm`, `acl`, `armnn`, `migraphx`, `vitis`, `rknpu`, `vsinpu`, `webgpu`, plus `nvrtx`
  — confirmed from primary source: `features` object of
  [crates.io API — ort v2.0.0-rc.13](https://crates.io/api/v1/crates/ort/2.0.0-rc.13).
  This confirms CPU (default), CUDA, and DirectML are all real, first-party-documented
  execution providers, satisfying the Windows CPU/CUDA/DirectML requirement structurally
  — confirmed (feature flags exist); *how well DirectML performs for this specific
  workload* is not something this research measured — could not verify (performance).

- `tract` (sonos) is a genuine pure-Rust ONNX runtime alternative, but far less used:
  crates.io shows only **1,228 downloads/month**, current version `0.23.5` (released
  2026-08-19, i.e. actively maintained) — confirmed from primary source:
  [crates.io API — tract](https://crates.io/api/v1/crates/tract). Its own docs report
  **~85% pass rate on the ONNX backend test suite**, full passes on the "real life"
  integration models (ResNet50, Inception, etc.), and explicitly calls out **Tensor
  Sequences and Optional Tensors as unsupported** because "tract wants to flow Tensors
  and nothing else" — confirmed from primary source:
  [sonos/tract README](https://github.com/sonos/tract/blob/main/README.md). Control-flow
  ops (`Loop`, `If`, `Scan` — the ONNX primitives a from-graph transducer decode loop
  would lean on) are not called out as supported in the README; the project's own
  framing (translate simple deployment graphs, not arbitrary dynamic-control-flow
  research graphs) suggests it is not built for that — inferred, not confirmed.

- **Practicality of the 3-session, per-timestep loop in Rust:** both `ort` and `tract`
  expose the same basic shape — construct a `Session` from a model file/bytes once,
  then call `run()` repeatedly with fresh input tensors, reading output tensors back
  into Rust-owned buffers. Since NeMo's own recommended deployment path for RNNT
  (`ONNXGreedyBatchedRNNTInfer`, see Q1) is *already* "hold onto encoder-output +
  decoder-hidden-state and drive 2–3 ONNX sessions across a Python `while` loop," the
  same architecture is directly portable to Rust: hold the encoder session's per-frame
  output plus the RNN/prediction-network hidden state as plain Rust structs between
  `ort::Session::run()` calls, no different in kind from how any other stateful-RNN
  inference loop is written by hand in Rust already. This is architecturally practical
  with `ort`'s session/tensor API — **inferred** (reasoned from the API shape and
  NeMo's own Python reference loop; no first-hand report of someone doing this exact
  port to Rust was found — see Q4).

---

## Q3. `candle` — Conformer / FastConformer / RNNT support

- Direct listing of `candle-transformers/src/models` (GitHub API, current `main`)
  contains **no** `conformer`, `fastconformer`, `transducer`, `rnnt`, or `nemo` entry of
  any kind. — confirmed from primary source:
  [huggingface/candle — candle-transformers/src/models](https://github.com/huggingface/candle/tree/main/candle-transformers/src/models)
  (directory listing fetched via GitHub API).
- Speech/audio models that **do** exist in that directory: `whisper`, `encodec`,
  `parler_tts.rs`, `metavoice.rs`, `mimi`, `dac.rs`, `snac.rs`, `voxtral`. No
  `wav2vec2` entry was found in this directory as of the current `main` — confirmed
  (absence in this listing; candle has had wav2vec2-family work in the past via other
  example paths, but not in the current models directory scanned here — could not
  verify further without broader repo-wide search).
- candle's only ASR-adjacent streaming/production example is Whisper: there is both a
  batch `whisper` example and a `whisper-microphone` example in
  `candle-examples/examples/`, supporting the full OpenAI Whisper size lineup
  (tiny→large-v3). — confirmed from primary source:
  [candle-examples/examples/whisper](https://github.com/huggingface/candle/tree/main/candle-examples/examples/whisper),
  [candle-examples/examples/whisper-microphone](https://github.com/huggingface/candle/tree/main/candle-examples/examples/whisper-microphone).
- **Conclusion: candle has zero first-party or example-level support for the
  Conformer/FastConformer/RNNT model family Typhoon uses.** Its speech-model prior art
  is entirely CTC/attention-decoder style (Whisper) or codec/TTS models, not
  streaming transducers. — confirmed (by absence, from the primary listing above).

---

## Q4. Existing open-source Rust projects running NeMo Conformer/FastConformer transducer ASR

**One directly relevant, real, and reasonably mature project was found: `sherpa-onnx`
(k2-fsa), which is C++ (not pure Rust) but ships first-party official Rust bindings and
explicitly documents converting NVIDIA NeMo transducer checkpoints to ONNX and running
them.**

- `sherpa-onnx` is the actual, working prior art for "run a NeMo-family transducer
  through ONNX with a hand-rolled decode loop, exposed to Rust." Its docs list
  pre-converted NeMo transducer models (Parakeet TDT 0.6B v2/v3, GigaAM Russian) and
  state the conversion methodology (export via NeMo, quantize, extract vocab) —
  confirmed from primary source:
  [NeMo transducer-based Models — sherpa-onnx](https://k2-fsa.github.io/sherpa/onnx/pretrained_models/offline-transducer/nemo-transducer-models.html).
  It ships an official `rust-api-examples` directory and a `sherpa-onnx` crate —
  confirmed from primary source: [k2-fsa/sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx)
  (README language-bindings list, `rust-api-examples/` directory) and crates.io API data
  (`sherpa-onnx` crate: version `1.13.6`, 260,259 total downloads, 239,093 recent
  downloads, actively published as of 2026-08-24) —
  [crates.io API — sherpa-onnx](https://crates.io/api/v1/crates/sherpa-onnx).
  **Caveat:** none of sherpa-onnx's published NeMo transducer models are Thai, and the
  flagship one is explicitly non-streaming; the k2-fsa#790 thread (Q1) shows a user
  attempting the streaming-NeMo-transducer export path hitting unresolved friction. So
  this is real, working prior art for the *general pattern* (NeMo transducer → ONNX →
  Rust via sherpa-onnx), not a proof that Typhoon's streaming variant would drop in
  cleanly. — confirmed (pattern exists) / inferred (transferability to Typhoon
  specifically, and to the streaming/cache-aware case).
- A second, smaller Rust project built directly on top of sherpa-onnx was found:
  [`aivo0/rust-asr-server`](https://github.com/aivo0/rust-asr-server), described as a
  "High-performance WebSocket streaming ASR server in Rust. Supports sherpa-onnx,
  FastConformer, and Parakeet models" — confirmed to exist from primary source (repo
  title/description in search result); not independently verified for depth/maturity
  beyond its own GitHub description — could not verify further (did not clone/inspect
  source).
- A third data point, **not open source**: VoxRT (voxrt.com) is a commercial/proprietary
  mobile SDK whose own docs state it is *"a from-scratch inference runtime for on-device
  speech models, built with a custom Rust core"* that runs FastConformer 32M for
  streaming ASR on iOS/Android, explicitly **without** ONNX Runtime, PyTorch Mobile, or
  LiteRT (i.e. a bespoke Rust tensor-op implementation, not built on `ort`/`tract`). The
  wrapper libraries are Apache-2.0 but the compiled runtime itself
  (`libvoxrt_silero.so` etc.) is proprietary, owned by Elephant Enterprises LLC. —
  confirmed from primary source: [VoxRT docs — VAD for Android](https://voxrt.com/docs/vad-android).
  This is useful signal that "Rust + FastConformer streaming" is commercially viable
  enough that someone built a closed-source product doing it, but it is **not usable
  as a dependency or reference implementation** since the runtime internals aren't
  public. — confirmed (existence, license status) / inferred (as evidence of general
  feasibility).
- No project was found that runs a NeMo Conformer/FastConformer transducer via **FFI
  directly into NeMo/PyTorch from Rust** (e.g. `pyo3`/`tch-rs` calling into a live NeMo
  model) as opposed to going through an ONNX export step first. — could not verify / no
  evidence found (searched GitHub, general web search; this is a negative result worth
  noting: nobody appears to be doing "Rust drives PyTorch NeMo directly," everyone doing
  Rust+NeMo-family-transducer goes via ONNX export first, per the sherpa-onnx pattern
  above).
- No Hacker News or Reddit (r/rust, r/MachineLearning) thread specifically about
  running NeMo/FastConformer/RNNT ASR from Rust was found in general web search during
  this research pass. — could not verify / no evidence found (this is a negative result,
  not a claim that no such discussion exists anywhere).

---

## Q5. Fallback — Thai-capable, Rust-bindable ASR (Whisper family)

- **`whisper-rs`** is a real, currently-maintained binding to `whisper.cpp` (C++, not
  Rust — so this is Rust-*bindable*, not pure-Rust). Per crates.io API data: current
  version `0.16.0` (published 2026-03-12), 1,003,340 total downloads, 572,975 recent
  downloads, 28 published versions since 2022-10-10, description *"Rust bindings for
  whisper.cpp"* — confirmed from primary source:
  [crates.io API — whisper-rs](https://crates.io/api/v1/crates/whisper-rs). Ownership
  moved: the GitHub mirror (`tazz4843/whisper-rs`) was archived, and primary
  development continues at
  [codeberg.org/tazz4843/whisper-rs](https://codeberg.org/tazz4843/whisper-rs) per the
  crate's own `repository` field in the registry metadata — confirmed from primary
  source (registry metadata). Feature flags include `cuda`, `coreml`, `hipblas`,
  confirming GPU-accelerated backends are wired up, not just CPU — confirmed from
  primary source (crate's published `features` list).
- **Whisper via ONNX + `ort`:** not independently re-verified in this pass beyond
  general knowledge that Hugging Face Optimum documents an ONNX export path for
  Whisper — could not verify to primary-source depth in this research session (time did
  not permit fetching Optimum's docs directly); treat as **plausible but unconfirmed
  here**, and prefer `whisper-rs`/`whisper.cpp` as the better-evidenced Rust path since
  it was confirmed above.
- **`candle`'s Whisper example** is real and native Rust (no C++ dependency): both a
  batch and a live-microphone example exist, covering the full official OpenAI Whisper
  model size lineup (`tiny` through `large-v3`) — confirmed from primary source (Q3
  citations above:
  [whisper example](https://github.com/huggingface/candle/tree/main/candle-examples/examples/whisper),
  [whisper-microphone example](https://github.com/huggingface/candle/tree/main/candle-examples/examples/whisper-microphone)).
  This is the closest thing to a "pure Rust, same-day-usable" ASR path available today,
  **if** Whisper's Thai accuracy and hallucination behavior are acceptable (see below).
- **Thai language support in Whisper:** OpenAI's Whisper is multilingual and Thai is
  among its trained/supported languages; because Thai (like Chinese/Japanese/Lao/Burmese)
  doesn't use spaces, OpenAI evaluates and reports it with **CER instead of WER** —
  confirmed from primary source: OpenAI's own language-support documentation states
  Thai is supported and clarifies the CER convention for non-spacing languages
  ([Whisper — Supported Languages](https://openai-whisper.mintlify.app/concepts/languages)),
  and the original Whisper paper's data-processing section documents the
  space-insertion/CER handling for exactly this language group (arXiv:2212.04356,
  "Robust Speech Recognition via Large-Scale Weak Supervision"). — confirmed
  (qualitative claim: Thai is supported, CER is the reported metric).
  **This research could not extract an exact numeric Thai CER/WER figure** from the
  Whisper paper's Appendix D tables (PDF page-rendering was unavailable in this
  environment, and no secondary source surfaced the specific number verbatim) — could
  not verify (exact figure). By contrast, Typhoon's own model card gives an exact,
  concrete number: **CER 0.0984** on its evaluation set — confirmed from primary source
  (Q1 citation, [typhoon-ai/typhoon-asr-realtime](https://huggingface.co/typhoon-ai/typhoon-asr-realtime)).
  So a rigorous side-by-side numeric comparison could not be completed here; what can be
  said with confidence is that Typhoon publishes one Thai-specific CER figure and OpenAI
  Whisper's own materials confirm Thai is a supported, CER-evaluated language without
  this research turning up its exact figure.

### Hallucination/repetition regression risk (explicitly flagged, per this repo's CLAUDE.md)

This repo's `CLAUDE.md` states the reason a transducer (Typhoon) was chosen over
Whisper is specifically that *"transducers don't hallucinate/loop on short clips the way
Whisper does, so no dedup logic is needed."* This is corroborated by real,
primary-source bug reports against the exact binding chain this fallback would use:

- **whisper.cpp issue #1724, "Hallucination on silence"**: reports that even ~1s of
  trailing silence causes whisper.cpp to fabricate text, and that this does *not* happen
  under `transformers`/`whisperx` (which use VAD) — confirmed from primary source:
  [ggml-org/whisper.cpp#1724](https://github.com/ggml-org/whisper.cpp/issues/1724).
- **whisper.cpp issue #3744**, an open proposal to reduce "repetition hallucinations in
  long-form decoding," describing the decoder getting "stuck in a self-reinforcing
  repetition loop" caused by previous-text conditioning — confirmed from primary
  source: [ggml-org/whisper.cpp#3744](https://github.com/ggml-org/whisper.cpp/issues/3744).
- **whisper.cpp discussion #2286**, "Improving hallucinations and repetitions": multiple
  users independently report Whisper "easily get[ting] into an endless repetition loop"
  especially after silence/noise, with workarounds suggested (`--context 64`,
  `--entropy-thold 2.6`) rather than a fix — confirmed from primary source:
  [ggml-org/whisper.cpp#2286](https://github.com/ggml-org/whisper.cpp/discussions/2286).
- **openai/whisper discussion #1606**, "Hallucination on audio with no speech," is the
  same failure mode reported directly against the reference OpenAI implementation, not
  just the whisper.cpp port — confirmed from primary source:
  [openai/whisper#1606](https://github.com/openai/whisper/discussions/1606).

Given this repo's pipeline (`src/vad.rs::Segmenter`) already produces short, VAD-bounded
utterance clips — exactly the audio shape (short, silence-bounded) that these issues say
triggers Whisper hallucination/repetition — swapping the transducer for any
Whisper-family model (via `whisper-rs` or candle's Whisper) is **not a like-for-like
swap**: it reintroduces a failure mode this codebase was explicitly built to avoid, and
the project would very likely need to reintroduce dedup/hallucination-suppression logic
that CLAUDE.md currently states is unnecessary. — confirmed (the risk is real and
documented against the exact tools in play); the *severity* on this repo's specific
short-clip VAD segments was not empirically measured in this research pass — inferred.

---

## Bottom line

**A like-for-like pure-Rust replacement of Typhoon (same FastConformer-Transducer
architecture, same accuracy characteristics, running in-process in Rust) is
(b) plausible with significant engineering work — not (a) feasible today, and not
(c) infeasible.**

Reasoning:

- NeMo's own export path for RNNT/transducer models is real but only ever produces
  **two separate ONNX graphs** (encoder; decoder+joint) with the decode loop left to be
  hand-written in the host language — this is documented by NVIDIA itself, not merely
  a rumor (Q1). That reimplementation is a known, bounded, but nontrivial engineering
  task — someone has to port `ONNXGreedyBatchedRNNTInfer`'s logic to Rust.
- `ort` is mature enough (16M+ downloads, first-party CUDA/DirectML/CPU execution
  provider features) to host that Rust decode loop; `tract`'s far smaller adoption and
  documented gaps around dynamic control flow make it the weaker of the two options
  (Q2).
- `candle` has **no** Conformer/FastConformer/RNNT support at all today — it is not a
  viable path for this model family without writing the architecture from scratch in
  candle (Q3).
- The closest existing prior art is `sherpa-onnx` (C++ core, official Rust bindings),
  which already proves the NeMo-transducer→ONNX→Rust pattern works for *other*
  languages/models — but nobody has done this for Typhoon or for Thai specifically, and
  even sherpa-onnx's own users hit friction exporting streaming NeMo transducer models
  (vocabulary extraction failures, unclear streaming wiring) (Q4).
- **No ONNX export of `typhoon-asr-realtime` exists anywhere** that this research could
  find — the HF repo ships only the raw 462MB `.nemo` checkpoint. Any pure-Rust path
  starts from zero: someone has to run NeMo's own export scripts against this specific
  checkpoint, likely hit the same vocabulary/config friction others have hit with
  FastConformer-Transducer models, and then port the decode loop to Rust — real work,
  not a recompile (Q1, Q4).

**Best fallback if the exact model can't move to Rust:** stay on the current Python/NeMo
service for STT (it already works and is isolated behind an HTTP boundary per this
repo's own architecture), or — if a genuinely in-process Rust ASR is required — use
`whisper-rs` (binding to `whisper.cpp`) or candle's native Whisper example, both of which
are real, maintained, Thai-capable today (Q5). **This fallback carries a real regression
risk that should be called out explicitly:** this repo's `CLAUDE.md` states the
transducer was chosen specifically to avoid Whisper-style hallucination/repetition
looping on short clips, and that exact failure mode — hallucination on silence,
repetition loops after silence/noise — is independently documented against both
`whisper.cpp` and the reference OpenAI Whisper implementation (Q5 citations). Moving to
a Whisper-family fallback would very likely require reintroducing the dedup/hallucination
suppression logic this codebase currently doesn't need.
