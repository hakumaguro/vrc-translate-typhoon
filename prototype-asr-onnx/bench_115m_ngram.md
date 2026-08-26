# ASR benchmark: Candidate A (115M) + KenLM n-gram shallow fusion

Produced for #17 (child of #12), against the same 67-clip real Thai corpus and
methodology as #11 / #16 (`prototype-asr-onnx/testclips/`, ground truth
`manifest.tsv`). Whole-utterance (buffer-then-decode) evaluation, same as
#11's Phase 1 and #16 — true streaming-mode metrics are out of scope per
both tickets.

## Setup

- **Model**: `typhoon-ai/typhoon-asr-streaming-115m`, exported to ONNX via a
  new `service/export_onnx_115m.py` (copy of `service/export_onnx.py`
  targeting the streaming checkpoint) into `service/typhoon_export_115m/`
  (gitignored, never overwrites the production `service/typhoon_export/`).
  Same encoder/decoder-joint shapes as the production `typhoon-asr-realtime`
  export (512/640-dim, 2048+blank vocab) — it's a direct finetune.
- **N-gram model**: `typhoon-ai/typhoon-asr-streaming-115m-ngram`'s
  `ngram_4gram_bpe2048.arpa` (KenLM 4-gram ARPA text, 2,699,234,628 bytes,
  104,779,312 total n-gram lines: 2,045 unigrams / 1,962,728 bigrams /
  30,930,696 trigrams / 71,883,843 4-grams), downloaded to
  `service/ngram_115m/` (gitignored).
- **Scorer**: hand-rolled pure-Rust ARPA backoff scorer,
  `src/asr/arpa.rs` — KenLM's own documented query-time recursive backoff
  algorithm, not KenLM itself (no Rust binding exists that's maintained or
  Windows-verified — see #14's research,
  `docs/research/kenlm-ngram-fusion.md` on branch
  `research/kenlm-ngram-fusion`). N-gram tables are sorted `[i32; 4]`-keyed
  arrays with binary-search lookup (not a trie/hashmap), sized to load and
  query this file in reasonable time rather than for production use.
  7 unit tests cover backoff-chain arithmetic by hand (double-backoff,
  OOV fallback, BOS scoring, malformed-token rejection).
- **Token encoding quirk** (reverse-engineered, documented in
  `src/asr/arpa.rs`'s module doc): the ARPA file encodes each subword token
  as `chr(vocab_id + 100)`, *not* literal decoded text — chosen so every
  mapped character lands at/above `chr(100)` ('d'), clear of the ASCII
  whitespace/control range that would otherwise corrupt this text format's
  own separators. `<unk>`/`<s>`/`</s>` are the only literal-text entries
  (standard KenLM convention). Confirmed by cross-referencing the file's
  2,045-entry unigram section against `vocab.txt`: codepoints span exactly
  `[100, 2147]` with 6 gaps (ids 1–5 = `vocab.txt`'s `<s>`/`</s>`/`<pad>`/
  `<bos>`/`<eos>` slots, plus one pruned rare token).
- **Fusion**: `src/asr/decode_ngram.rs`, a standalone copy of
  `src/asr/decode.rs`'s greedy loop (production `decode.rs` is untouched).
  Per decode step: `log_softmax` the joint network's output (idempotent if
  it's already log-probabilities), rank non-blank candidates by acoustic
  score, add `alpha * lm_logprob` (converted log10→ln) to the **top 32**
  candidates only, then argmax over the combined vector. LM context is a
  rolling 3-token window (4-gram order), seeded with the ARPA `<s>`
  sentinel, advancing only on non-blank emission (mirroring how the
  decoder's own `h`/`c` state already advances only on non-blank).
  4 unit tests, including one that constructs a close acoustic tie and
  confirms a strongly-weighted LM term can flip it.
- **Why top-32, not full-vocab, fusion**: exhaustively scoring all ~2048
  vocab entries at every decode step against a 100M-entry table was
  measured to be impractical for this ticket's timebox (order of billions
  of binary searches over the full corpus). Restricting to the acoustic
  model's own top candidates is a standard, documented shallow-fusion
  shortcut — the Typhoon project's own `SHALLOW_FUSION.md` (cited in #14's
  research) states fusion "re-ranks candidates... it cannot recover sounds
  the model never produced," so only already-plausible tokens can win after
  a bounded log-prob nudge. In practice the ARPA model itself loads and
  sorts in **36.7s**, and per-clip decode overhead was modest (see latency
  below) — the top-K restriction is a legitimate design choice here, not a
  workaround for an otherwise-unworkable runtime.
- **Alpha**: swept 0.1 and 0.5 (Typhoon's own documented range is
  0.3–0.7). 0.5 is reported as the headline `+ngram` number below
  (midpoint of the documented range); 0.1 is reported alongside to show the
  trend is not an artifact of one over-aggressive weight choice.

## Results

| | Baseline (#11, realtime model, in-process Rust) | 115M ASR-only (re-run for this ticket) | 115M + n-gram (alpha=0.5) | 115M + n-gram (alpha=0.1) |
|---|---|---|---|---|
| Exact match vs. ground truth | 39/67 (58.2%) | 30/67 (44.8%) | 22/67 (32.8%) | 29/67 (43.3%) |
| CER vs. ground truth (micro / macro) | 11.63% / 20.51% | 14.08% / 22.90% | 19.65% / 34.16% | 14.96% / 25.43% |
| WER (macro, whitespace-tokenized — see caveat) | not computed in #11 | 55.22% | 68.66% | 56.72% |
| Numeric accuracy (exact-match on number-bearing clips) | not computed in #11 | 2/4 (50.0%) | 1/4 (25.0%) | 2/4 (50.0%) |
| STT latency ms (mean / median / p95) | 123.0 / 93 / 260 | 379.7 / 310 / 884 | 452.4 / 379 / 986 | 508.5 / 434 / 986 |

Full per-clip results: `bench_results_115m_asr_only.tsv` and
`bench_results_115m_ngram.tsv` (the latter is the alpha=0.5 run — the
alpha=0.1 sweep's raw TSV was not preserved separately, only its printed
summary above, since the deliverable is the alpha=0.5 comparison).

Note the 115M candidate's ASR-only numbers already trail the current
production model (#11's baseline) by a wide margin (44.8% vs. 58.2% exact
match) when run whole-utterance rather than in its native streaming mode —
consistent with #16's own scope note that this evaluates the model outside
its intended streaming operating mode. That gap is `#16`'s finding to own;
this ticket's job is the **delta from ASR-only to +ngram**, below.

## Delta: ASR-only → +ngram (the ticket's actual question)

At alpha=0.5 (headline):

| Metric | ASR-only | +ngram | Delta |
|---|---|---|---|
| Exact match | 30/67 (44.8%) | 22/67 (32.8%) | **-8 clips (-12.0 points)** |
| CER micro | 14.08% | 19.65% | **+5.57 points (worse)** |
| CER macro | 22.90% | 34.16% | **+11.26 points (worse)** |
| WER macro | 55.22% | 68.66% | **+13.44 points (worse)** |
| Numeric accuracy | 2/4 (50.0%) | 1/4 (25.0%) | **-1 clip (worse)** |
| STT latency (mean) | 379.7ms | 452.4ms | **+72.7ms (+19.1% slower)** |
| Resource cost | ~480MB ONNX bundle (per CLAUDE.md) | +2.7GB ARPA file on disk, +36.7s one-time load, +~2.5GB RAM for parsed/sorted n-gram tables | **substantially larger** |

At alpha=0.1 the regression is smaller (44.8%→43.3% exact match, a single
clip) but still a regression, not an improvement — the direction is
consistent across both weights tested, not just a symptom of picking too
strong an alpha.

**Net effect: n-gram shallow fusion made results worse on every axis
measured here** — exact match, CER, WER, numeric accuracy, latency, and
resource cost. This is the opposite of NVIDIA's own reported outcome for a
different candidate (Nemotron 0.6B: keyword recall 16.6%→20.4% "at neutral
CER," per #14's research) — the two aren't the same model/decoder/dataset
combination, so this result doesn't contradict NVIDIA's, but it does mean
fusion doesn't transfer for free to this codebase's setup.

### What's actually going wrong

Comparing per-clip hypotheses between ASR-only and +ngram(0.5): **0
improvements beyond 1 clip, 9 regressions**, all 9 regressions on short
utterances (single words or short phrases):

- `ccost_S1_WL_12_u1`: ref `ปาน` → ASR-only `ปาน` (correct) → +ngram `` (empty!)
- `ccost_S1_WL_12_u14`: ref `ตัน` → ASR-only `ตัน` (correct) → +ngram `` (empty!)
- `ccost_S1_WL_12_u7`: ref `การ` → ASR-only `การ` (correct) → +ngram `` (empty!)
- `ccost_S1_WL_34_u2`: ref `ถัง` → ASR-only `ถัง` (correct) → +ngram `` (empty!)
- `ccost_S1_INT_1_u8`: ref `ก็ทำอะไรอยู่` → ASR-only correct → +ngram `ก็ทำอะไร` (dropped last word)
- `ccost_S1_INT_2_u4`: ref `แล้วคือเราไม่ได้ทำ` → ASR-only correct → +ngram `แล้วคือเราไม่ได้` (dropped last word)
- `ccost_S1_INT_2_u6`, `ccost_S1_INT_3_u2`, `ccost_S1_WL_34_u4`: same truncation pattern

One improvement: `ccost_S1_WL_12_u3`, ref `ป่าน` — ASR-only `ปาน` (missing
tone mark) → +ngram `ป่าน` (correct).

The dominant failure mode is **premature truncation/deletion on short,
context-poor utterances** — the LM, trained on connected speech, gives weak
support to isolated single-word utterances (especially right after the
synthetic `<s>` seed with no real sentence context), so the fused score
tips toward blank (unaffected by fusion) instead of continuing to emit real
tokens. This is a plausible, mechanistically-explained regression, not
obviously an implementation bug — but see Caveats for where an
implementation choice could still be contributing.

## Caveats

- **Alpha only lightly swept** (2 values, both from a documented "typical"
  range). It's possible a much smaller weight (well below the documented
  0.3–0.7 "typical" band) stops hurting, but the monotonic trend observed
  here (0 → 0.1 → 0.5 all successively worse) argues against fusion being a
  net win at *any* weight for this specific setup rather than for a
  narrower-than-documented sweet spot existing untested.
- **Top-32 candidate restriction** (see Setup) is a deliberate, documented
  approximation, not exhaustive fusion — see the module doc in
  `src/asr/decode_ngram.rs` for the full reasoning. It's very unlikely to
  explain the truncation failure mode above (blank is always in the
  argmax pool unmodified; the top-32 restriction only affects which
  *non-blank* candidates get a boost, and blank winning more often is
  exactly the observed symptom) but is noted for completeness.
- **Log-space combination assumption**: the joint network's ONNX `outputs`
  tensor is treated as either raw logits or already-log-probabilities by
  applying `log_softmax` unconditionally (idempotent either way — see code
  comment in `decode_ngram.rs`). This is believed correct but wasn't
  independently verified against NeMo's own export config.
  Note this benchmark's ASR-only decode path (`decode.rs`, used for the
  115M-ASR-only column) does **not** apply `log_softmax` at all (plain
  argmax over raw output, matching production `src/asr.rs`) — so the
  ASR-only and +ngram columns' *acoustic* token selection would only differ
  if `log_softmax` changed the argmax ordering, which it structurally can't
  (monotonic transform); the two columns are decoding identically before
  any LM term is added.
- **Single-hypothesis greedy decode, not beam search**: matches production
  `decode.rs`'s design (see its own header comment), but shallow fusion is
  more commonly evaluated with beam search in the literature/NeMo's own
  reference implementation — a bad early token choice under greedy decode
  has no way to be revisited even if the LM would have preferred a
  different path in hindsight.
- **WER methodology**: this corpus's Thai reference transcripts have no
  whitespace word boundaries (Thai script doesn't space-delimit words), so
  whitespace-tokenized WER largely degenerates toward a sentence-level
  exact/not-exact signal rather than a true word-error-rate — reported
  because the ticket asked for it, not as a more informative metric than
  CER on this corpus. Take the WER column as directionally consistent with
  CER/exact-match here, not as an independently calibrated number.
  Similarly, **numeric accuracy** is defined as exact-match rate restricted
  to the 4 clips whose reference contains a spelled-out Thai number word or
  a digit (this corpus has no digit-transcription cases) — a small sample,
  reported for ticket-completeness rather than as a statistically solid
  read.
- **Latency** numbers are single-machine, single-run wall-clock (no warm-up
  averaging across repeated runs) — the alpha=0.1 run's mean latency
  (508.5ms) being higher than alpha=0.5's (452.4ms) despite doing
  materially the same per-step work is very likely just cross-run system
  noise, not a real alpha-dependent effect; only the ASR-only vs. any-ngram
  latency gap (the fixed per-step LM-scoring cost) should be read as a
  reliable signal, not exact figure-to-figure comparisons across the two
  ngram runs.
- **`decode_ngram.rs`/`arpa.rs` are benchmark-only code**, not wired into
  `src/asr/mod.rs` or the shipped app in any way — `src/asr/decode.rs` and
  `src/asr.rs` (production) are byte-for-byte unmodified by this ticket.

## Conclusion

N-gram shallow fusion, as implemented and measured here, is a net negative
for Candidate A (115M) on this corpus: it makes exact match, CER, WER,
numeric accuracy, latency, and resource footprint all worse, with the
dominant failure mode being premature truncation on short utterances. This
is a real, reproducible result (consistent direction across two alpha
values, mechanistically explained per-clip), not a forced/fabricated
number — but see Caveats above for what would need more investigation
before treating the magnitude as final (fuller alpha sweep, beam search,
independent verification of the log-space assumption). For the map's
decision ticket (#20): this result argues against **C. Streaming 115M +
NGram** as the winning configuration relative to plain **B. Streaming
115M**, on top of B's own ASR-only numbers already trailing the current
baseline (#16's finding, not re-litigated here).
