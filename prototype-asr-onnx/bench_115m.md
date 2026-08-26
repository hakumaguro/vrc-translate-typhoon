# ASR benchmark: Candidate A (typhoon-asr-streaming-115m) vs #11 baseline (typhoon-asr-realtime)

Issue #16 (child of #12, evaluating Typhoon ASR Streaming models). Same offline
whole-utterance methodology as #11 (`examples/asr_bench.rs`): the 67-clip Thai
corpus (`prototype-asr-onnx/testclips/`, built for #3), run through the actual
in-process Rust ASR pipeline (`src/asr/{mel,decode,vocab}.rs`) via a new
`examples/asr_bench_115m.rs`, scored against ground truth.

`typhoon-ai/typhoon-asr-streaming-115m` is a direct HF-tagged finetune of the
production `typhoon-ai/typhoon-asr-realtime` checkpoint. Exported with a
parameterized copy of `service/export_onnx.py` (`service/export_onnx_115m.py`)
into `service/typhoon_export_115m/` (gitignored, not committed, same as the
production export dir).

## Export: clean drop-in

Confirmed clean — no code changes needed to the decode pipeline:

- `model.list_export_subnets()` → `['encoder', 'decoder_joint']`, same as production.
- Same tensor names on both graphs: encoder `audio_signal`/`length` →
  `outputs`/`encoded_lengths`; decoder/joint `encoder_outputs`/`targets`/
  `target_length`/`input_states_1`/`input_states_2` →
  `outputs`/`prednet_lengths`/`output_states_1`/`output_states_2`.
- Same shapes: encoder output dim 512, decoder/joint hidden dim 640,
  vocab+blank 2049 (2048-token SentencePiece vocab, identical special-token
  layout to the production `vocab.txt`).
- Near-identical file sizes (encoder 456,052,651 vs. 456,050,599 bytes;
  decoder/joint 26,584,368 vs. same-family production file) — consistent with
  a finetune of the same architecture and parameter count, not a distilled or
  restructured model.

The only production-code change was additive: `TyphoonAsr::new_from_files()`
in `src/asr/mod.rs`, a thin wrapper so the benchmark can point the existing
pipeline at an arbitrary directory without touching `TyphoonAsr::new()`'s
production `service/typhoon_export/` lookup.

## Results

| | Baseline (#11, typhoon-asr-realtime) | Candidate A (typhoon-asr-streaming-115m) |
|---|---|---|
| Exact match vs. ground truth | 39/67 (58.2%) | 30/67 (44.8%) |
| CER vs. ground truth (micro / macro) | 11.63% / 20.51% | 14.08% / 22.90% |
| WER vs. ground truth (micro) | not measured in #11 | 55.22% |
| stt latency ms (mean / median / p95) | 123.0 / 93 / 260 | 467.5 / 406 / 981 |

**WER caveat:** the corpus's Thai reference transcripts have no whitespace
word boundaries (Thai script doesn't space-delimit words), so the
whitespace-split WER computed here is effectively 1 − exact-match-rate at the
utterance level for most rows (single "word" per reference), not an
independent signal from exact match. Kept for completeness since the ticket
asked for it, but CER is the meaningful metric on this corpus.

**Numeric accuracy:** only 4/67 clips (6%) exercise numeric content at all,
and all four are spoken-out Thai numeral *words*, not digits — no clip in the
corpus contains Arabic numerals (0-9) or Thai numeral glyphs (๐-๙):
- `ccost_S1_INT_1_u0` — "สามถึงสี่" (three to four) — numeral words correct, exact match
- `ccost_S1_INT_1_u1` — "สิบห้าถึงยี่สิบ" (fifteen to twenty) — numeral words correct, exact match
- `ccost_S1_INT_3_u2` — "สองวันหนึ่งคืน" (two days one night) — numeral words correct, exact match
- `ccost_S1_INT_3_u4` — "สองถึงสาม" (two to three) — numeral words correct; utterance not exact match, but the error is a dropped filler word (`อะ`) elsewhere in the sentence, not a numeral error

Candidate A got the numeral words right in all 4/4 clips that contain any
numeric speech. The sample is too small (6% of the corpus) to draw a general
conclusion about numeric-transcription reliability either way.

## Head-to-head vs. baseline (per-clip, not just vs. ground truth)

Diffing this run's per-clip hypotheses against #11's saved
`bench_results_rust.tsv`:

### Regressions (11) — baseline was right, Candidate A wasn't
- `ccost_S1_ST_123_u0`: ref=`เธอขายข้าวมา` | baseline=`เธอขายข้าวมา` | 115m=`เธอขายข้าว` (drops trailing `มา`)
- `ccost_S1_INT_1_u4`: ref=`มีความรู้` | baseline=`มีความรู้` | 115m=`มีความ` (drops trailing `รู้`)
- `ccost_S1_INT_2_u0`: ref=`คุณครูที่มีความยุติธรรมมาก` | baseline=`คุณครูที่มีความยุติธรรมมาก` | 115m=`คุณครูที่มีความยุติธรรม` (drops trailing `มาก`)
- `ccost_S1_INT_2_u9`: ref=`ส่วนใหญ่ก็เป็นไลน์ค่ะ` | baseline=`ส่วนใหญ่ก็เป็นไลน์ค่ะ` | 115m=`ส่วนใหญ่ก็เป็นหลายค่ะ` (ไลน์/"Line" → หลาย/"many", homophone-ish confusion)
- `ccost_S1_INT_3_u0`: ref=`ถ้าไป` | baseline=`ถ้าไป` | 115m=`ถ้า` (drops trailing `ไป`)
- `ccost_S1_INT_3_u3`: ref=`ก็ไม่บ่อยครั้งค่ะ` | baseline=`ก็ไม่บ่อยครั้งค่ะ` | 115m=`ก็ไม่ไหวครั้งค่ะ`
- `ccost_S1_WL_12_u2`: ref=`ป๊า` | baseline=`ป๊า` | 115m=`ป๋า` (tone mark)
- `ccost_S1_WL_12_u12`: ref=`ปันเหลาลั่นนั่ง` | baseline=`ปันเหลาลั่นนั่ง` | 115m=`ปันเหรารั่นนั่ง`
- `ccost_S1_WL_34_u6`: ref=`ป้าน` | baseline=`ป้าน` | 115m=`บ้าน`
- `ccost_S1_WL_34_u8`: ref=`ตาก` | baseline=`ตาก` | 115m=`แต่`
- `ccost_S1_WL_34_u14`: ref=`ล้าง` | baseline=`ล้าง` | 115m=`` (blank)

### Improvements (2) — Candidate A was right, baseline wasn't
- `ccost_S1_WL_12_u1`: ref=`ปาน` | baseline=`` (blank) | 115m=`ปาน`
- `ccost_S1_WL_12_u14`: ref=`ตัน` | baseline=`` (blank) | 115m=`ตัน`

### Other disagreements (9) — differ from each other, neither matches ground truth
See `bench_results_115m.tsv` / `prototype-asr-onnx/bench_results_rust.tsv` for the full per-clip diff.

## Pattern worth flagging: trailing-word truncation

4 of the 11 regressions (`ST_123_u0`, `INT_1_u4`, `INT_2_u0`, `INT_3_u0`) are
the same failure shape: Candidate A transcribes the utterance correctly up to
the last word, then stops — the final token is simply missing, not
substituted. This is a distinct pattern from the baseline's own error modes
(tone-mark confusion, dropped mid-sentence filler words, repetition dedup),
and shows up disproportionately often for a candidate with only 11 total
regressions.

Blank/empty-hypothesis rate is comparable between the two (7/67 for Candidate
A vs. 10/67 for baseline), and skews toward the same isolated single-syllable
"word list" (`WL_*`) clips for both — consistent with a known baseline
behavior on out-of-context isolated words, not a new problem introduced by
the candidate.

## Latency: likely an inference-mode mismatch, not raw model cost

Candidate A is ~3.8x slower on mean latency (467.5ms vs. 123.0ms) despite
identical tensor shapes and near-identical file sizes to the production
model. The slowdown doesn't track clip duration cleanly — sub-1-second
single-syllable clips still take 150–800ms, comparable to some 3+ second
clips — which points to per-utterance decode-loop overhead (more
decoder/joint calls per encoder frame in the greedy loop) rather than a
straightforward per-FLOP cost difference.

The likely explanation: `typhoon-asr-streaming-115m` is fine-tuned for
cache-aware causal streaming inference over small chunks (its name and HF
tags say so explicitly), and this benchmark runs it through the exact same
single-shot, whole-utterance, non-causal greedy decode loop
(`src/asr/decode.rs`) used for the non-streaming production model. That's an
inference-mode mismatch, not a defect in the model itself — running a
streaming-tuned checkpoint through a batch/offline decode harness it wasn't
tuned for plausibly explains both the extra decoder/joint calls (latency) and
the degraded accuracy (more truncation, more tone/homophone confusion) seen
here.

## Bottom line

As benchmarked under this repo's current whole-utterance offline harness,
Candidate A (`typhoon-ai/typhoon-asr-streaming-115m`) underperforms the
production baseline on every axis measured — exact match (44.8% vs. 58.2%),
CER (14.08%/22.90% vs. 11.63%/20.51% micro/macro), and latency (467.5ms vs.
123.0ms mean) — and should **not** replace the production model based on
these numbers alone.

That said, because this candidate is purpose-built for chunked/streaming
inference and this harness tests it in a mode it wasn't tuned for, this
result is not necessarily the last word on the model itself — it's a fair
verdict on "drop-in replacement via the existing offline decode loop," which
is what issue #16 asked for. A conclusive verdict on the model's value for
issue #12's actual goal (streaming migration) would need a decode harness
that feeds it audio in the chunked, cache-aware manner it was trained for —
out of scope for this benchmark ticket, but worth flagging for whoever picks
up the next #12 child ticket.

## Raw data

Full per-clip results: `prototype-asr-onnx/bench_results_115m.tsv`.
Corpus and methodology: `prototype-asr-onnx/testclips/` (67 clips, built for
#3), `examples/asr_bench_115m.rs`.
