# ASR benchmark: Candidate B (typhoon-asr-streaming-nemotron-0.6b) vs #11 baseline

Issue #18 (child of #12, evaluating Typhoon ASR Streaming models). Same
offline whole-utterance methodology as #11 (`examples/asr_bench.rs`) and #16
(`examples/asr_bench_115m.rs`): the 67-clip Thai corpus
(`prototype-asr-onnx/testclips/`, built for #3), scored against ground truth,
run non-causally in a single shot per clip. This is intentionally the same
test condition as #16, caveat and all - see "Inference-mode mismatch" below.

Unlike #16's candidate (a same-architecture finetune of the production
model), `typhoon-ai/typhoon-asr-streaming-nemotron-0.6b` is a genuinely
different base architecture (Nemotron 3.5 ASR Streaming: FastConformer-RNNT,
cache-aware, prompt-conditioned). Getting it running at all required:
reproducing issue #21's spike (`.nemo` → HF-Transformers checkpoint
conversion, plus the flat-vocab extraction workaround for the broken
aggregate-tokenizer conversion step), writing a new ONNX export script
(`service/export_onnx_nemotron.py`), and a parallel Rust decode/mel/harness
(`src/asr/decode_nemotron.rs`, `src/asr/mel_nemotron.rs`,
`examples/asr_bench_nemotron.rs`) - none of the production
`src/asr/{mod,decode,mel}.rs` fit this architecture's shape.

## Checkpoint conversion (reproducing #21)

Reproduced exactly, end to end, with no deviation from the spike's recipe:
downloaded the 2,563,993,600-byte `.nemo` file, ran `transformers`' own
unmodified `convert_nemotron3_5_asr_to_hf.py` (one Windows UTF-8 encoding
patch, per the spike), and extracted the flat 15,135-entry vocab straight
from `model_config.yaml`'s `labels:` list via
`service/nemotron_extract_vocab.py` (copied verbatim from the spike's
`docs/research/nemotron_extract_aggregate_vocab.py`). Confirmed again: the
`th-TH` prompt id is `32` in both the `.nemo`'s own `model_config.yaml` and
the converted `processor_config.json`'s `prompt_dictionary` - matches
`nvidia/nemotron-3.5-asr-streaming-0.6b`'s numbering exactly, i.e. Typhoon's
finetune did not renumber the base model's language prompt ids.

## ONNX export: what #13's graph-shape predictions got right and wrong

No official or community export script exists for the Thai-finetuned
Typhoon checkpoint specifically. `codavidgarcia/nemotron-3.5-asr-streaming-onnx`
(cited in #13's research) has a working, actively-referenced export script
for the *base* `nvidia/nemotron-3.5-asr-streaming-0.6b` checkpoint,
targeting genuinely chunked/cache-aware streaming ONNX graphs at a fixed
nominal chunk size (e.g. 560ms). `service/export_onnx_nemotron.py` adapts
that script's approach (same submodule-level reimplementation of the
encoder forward pass, same decoder/joiner shape) but exports a **single
"whole utterance, one shot" encoder graph** instead of per-chunk-size
streaming graphs - see "Inference-mode mismatch" below for why.

Confirmed against the real converted checkpoint (not guessed):

| | #13's prediction | Confirmed actual |
|---|---|---|
| Number of ONNX graphs | 3 (encoder/decoder/joiner) | 3 - correct |
| Mel bins | 80 → 128 | 128 - correct |
| Decoder LSTM layers | 1 → 2 | 2 - correct |
| Decoder/joint hidden dim | 640 (unchanged) | 640 - correct |
| `BLANK_INDEX` | "13087 vs 2048 - verify against real config" | **15135**, not 13087 - #13 guessed the *base* model's blank id (`vocab_size-1` for its 13,088-token vocab); Typhoon's checkpoint has a 15,136-token vocab (13,087 base + 2,048 Thai BPE + special tokens, per #21) so its blank id is `15135` |
| Prompt/language input | encoder-side one-hot fusion | correct - `prompt_ids` int64 input, one-hot over 128 `num_prompts` slots, fused via `prompt_projector` before `encoder_projector` |
| Encoder cache tensor count | "~96" (from codavidgarcia's README prose) | **75** input tensors: 24 `k_cache_*` + 24 `v_cache_*` + 3 `conv2d_cache_*` + 24 `conv1d_cache_*` - the README's "~96" appears to describe cache *frames* (56 per layer × more), not tensor *count* |
| FFT/hop/window/preemphasis | unchanged (80→128 mel bins only) | correct, **but incomplete**: the mel *normalization step* also differs (see below) - not mentioned in #13's prediction at all |

**The one correction that actually mattered for correctness, not just
bookkeeping:** `src/asr/mel.rs` (production) applies NeMo's
`normalize_batch(normalize_type="per_feature")` (per-mel-bin mean/std
normalization) after the log-mel step. The real
`NemotronAsrStreamingFeatureExtractor` (`transformers==5.15.1`, read
directly from the installed package, not assumed) does not - its own source
comment states outright: *"NemotronAsrStreaming never normalizes the mel
features."* `src/asr/mel_nemotron.rs` initially copied `mel.rs`'s
normalization step by analogy (a reasonable-looking assumption that turned
out wrong); it silently produced near-100% CER garbage - no crash, no NaN,
just wrong numbers - until caught by inspecting a couple of the worst
per-clip results and comparing against a known-good Python/ONNX Runtime
reference run of the same exported graphs. Removing the normalization step
fixed it completely (see "Results" below for the before/after). This is the
single riskiest kind of bug for this kind of port - worth flagging loudly
for anyone extending this work.

Encoder-vs-PyTorch ONNX Runtime parity (opset 17, dynamic time axis):
**3.4×10⁻⁵ max abs diff** on a synthetic 200-mel-frame input - clean export,
no precision concerns.

### The "whole utterance, one shot" encoder trick

The real model's encoder uses local sliding-window attention
(`sliding_window=57`, i.e. 56 frames of left context) with cache tensors
threaded across small fixed-size streaming chunks - there is no "offline,
unrestricted attention" mode exposed anywhere in the checkpoint or its
config. To satisfy this ticket's requirement to match #16's exact
methodology (non-causal, one-shot per clip) without building genuine chunked
streaming plumbing, `service/export_onnx_nemotron.py` exports the encoder as
NeMo's "first chunk" case (all caches zeroed - there is never a previous
chunk) but with a **dynamic time axis** covering the *entire* utterance in
one call, and computes the attention validity mask internally (masking only
the fictitious zero left-context slots) rather than accepting it as an
external input sized to a small nominal chunk length. Because the new
chunk's own K/V spans the whole utterance in this mode, the per-layer
attention softmax has nothing chunk-bounded left to restrict it to - it
degrades to full non-causal self-attention across the whole clip, which is
exactly the "one-shot, non-causal" condition the benchmark asks for. Verified
directly (not just reasoned about): a hand-written PyTorch reimplementation
of this exact scheme reproduced the ground-truth transcript for a 4.37s test
clip almost exactly (one tone-mark difference: `นะค่ะ` vs `นะคะ`), and the
final ONNX-exported graph reproduced the identical token sequence through
`onnxruntime` directly, confirming the dynamic axis genuinely generalizes
past the 200-frame example shape used to trace it.

## Results

| | Baseline (#11, typhoon-asr-realtime) | Candidate A (#16, typhoon-asr-streaming-115m) | Candidate B (typhoon-asr-streaming-nemotron-0.6b) |
|---|---|---|---|
| Exact match vs. ground truth | 39/67 (58.2%) | 30/67 (44.8%) | 29/67 (43.3%) |
| CER vs. ground truth (micro / macro) | 11.63% / 20.51% | 14.08% / 22.90% | 17.79% / 26.49% |
| WER vs. ground truth (micro) | not measured in #11 | 55.22% | 74.63% |
| stt latency ms (mean / median / p95) | 123.0 / 93 / 260 | 467.5 / 406 / 981 | 1205.7 / 1041 / 2450 |
| Latency vs. baseline | 1x | ~3.8x | **~9.8x** |

Candidate B underperforms the baseline on every axis, similarly to Candidate
A, and is worse than Candidate A on every axis except (very marginally)
exact-match count. Full per-clip results: `bench_results_nemotron.tsv`.

**Before the mel-normalization fix** (see above), the same harness against
the same corpus scored 0/67 exact match, 91.98%/94.58% CER micro/macro - a
useful data point on its own about how completely a plausible-but-wrong
feature-extraction assumption can break an otherwise-correct pipeline
without any error surfacing.

**Numeric accuracy:** not measurable on this corpus - none of the 67 clips
contain Arabic numerals or Thai numeral glyphs (same corpus #16 used; #16
found only spoken-out numeral *words* in 4/67 clips). The benchmark harness
computes a digit-run-preservation check for completeness but it is vacuous
here (0 clips with digits).

## Inference-mode mismatch: the same #16 pattern, more pronounced

#16 flagged that testing a streaming-tuned checkpoint through a whole-utterance,
non-causal, single-shot decode loop is likely the wrong mode for that model
and probably explains its regression. That exact pattern reappears here, and
more strongly:

- **Latency is worse, relatively:** ~9.8x the baseline's mean latency vs.
  Candidate A's ~3.8x, despite Candidate B being run through a decode loop
  with *fewer* total ONNX calls per step (separate decoder/joiner calls
  instead of one combined decoder_joint graph re-scoring every encoder frame
  every step). The 0.6B, 24-transformer-layer encoder's raw per-call cost
  plausibly dominates here rather than decode-loop overhead - see the
  latency/duration breakdown below.
- **Latency does not scale cleanly with clip duration, but for a different
  reason than #16's candidate:** short clips (<1s) still take 600-1600ms,
  and long clips (3-6s) take 1200-3600ms - there is a real but weak
  correlation with duration, dominated by an apparent fixed per-call floor
  around 600-900ms. This is consistent with a large, fixed-depth
  (24-layer) encoder forward pass costing roughly the same regardless of
  input length at these clip sizes, rather than #16's explanation (streaming
  tuning inflating the number of decode-loop iterations) - a different root
  cause landing on a similar symptom.
- **The exact same "trailing-word truncation" pattern #16 flagged reappears
  here, on different clips:** of the 9 clips where Candidate A (baseline
  streaming-tuned-but-same-architecture) got right and Candidate B got
  wrong, several are simply missing the last word or dropping a trailing
  syllable, not substituting a wrong one:
  - `ccost_S1_INT_1_u5`: ref `มันก็แตกต่างกันนะคะ` → B: `มันก็แตกต่างกัน` (drops trailing `นะคะ`)
  - `ccost_S1_INT_1_u8`: ref `ก็ทำอะไรอยู่` → B: `ก็ทำอะไร` (drops trailing `อยู่`)
  - `ccost_S1_INT_2_u4`: ref `แล้วคือเราไม่ได้ทำ` → B: `แล้วคือเราไม่ได้` (drops trailing `ทำ`)
  - `ccost_S1_INT_1_u3`, `ccost_S1_WL_12_u8`, `ccost_S1_WL_12_u9`, `ccost_S1_WL_34_u2`: all go completely blank (empty hypothesis) on short single-word clips
- **Blank-hypothesis rate is higher than both prior runs:** 11/67 for
  Candidate B vs. 7/67 for Candidate A vs. (per #16) 10/67 for the baseline -
  and skews toward the same short, isolated single-syllable "word list"
  (`WL_*`) clips as both prior runs. A plausible mechanism specific to this
  candidate's export: the "whole utterance as one first chunk" trick still
  zero-initializes 56 frames of left-context cache per layer regardless of
  how short the real utterance is, so a 0.5s clip (≈6-7 encoder frames after
  8x subsampling) spends most of its effective attention window looking at
  fictitious zero-valued cache rather than real audio - a distortion that a
  genuinely streaming, context-accumulating decode would not have.

Taken together, this reinforces #16's conclusion rather than contradicting
it: this whole-utterance offline harness is very likely the wrong evaluation
mode for cache-aware streaming-tuned checkpoints in general, not a
one-off quirk of the 115M candidate. A conclusive verdict on either
candidate's real value for #12's streaming-migration goal needs a genuine
chunked/cache-aware decode harness, which remains out of scope for both this
ticket and #16.

## Bottom line

Candidate B (`typhoon-ai/typhoon-asr-streaming-nemotron-0.6b`) is **fully
exportable to ONNX and runnable in-process via `ort`** - the checkpoint
conversion, ONNX export, and Rust integration all work end to end, which was
a genuine, previously-unresolved risk per #13's research. But under this
offline whole-utterance harness it underperforms both the production
baseline and Candidate A on every accuracy and latency axis measured
(43.3% exact match / 17.79%-26.49% CER / ~9.8x baseline latency), and should
**not** replace the production model based on these numbers. Given the
architecture is *inherently* streaming/cache-aware (unlike Candidate A, which
at least shared the production model's non-streaming-capable graph shape),
this candidate is plausibly the worst-served by this evaluation methodology
of the three models benchmarked so far - the case for revisiting it under a
genuine chunked-streaming harness before ruling it out entirely is stronger
here than it was for Candidate A.

## Raw data

Full per-clip results: `prototype-asr-onnx/bench_results_nemotron.tsv`.
Corpus and methodology: `prototype-asr-onnx/testclips/` (67 clips, built for
#3), `examples/asr_bench_nemotron.rs`. Export script:
`service/export_onnx_nemotron.py`. Vocab extraction:
`service/nemotron_extract_vocab.py`. Decode/mel harness:
`src/asr/decode_nemotron.rs`, `src/asr/mel_nemotron.rs` (additive - the
production `src/asr/{mod,decode,mel}.rs` are untouched).
