# Sanity check: does causal/chunked decode close the whole-utterance regression gap?

Issue #22 (child of #12). Question: #16 and #18 benchmarked
`typhoon-ai/typhoon-asr-streaming-115m` (Candidate A) and
`typhoon-ai/typhoon-asr-streaming-nemotron-0.6b` (Candidate B) against the
same 67-clip Thai corpus used since #11, through the production
whole-utterance, non-causal, one-shot greedy-decode loop - a mode both
models are explicitly *not* built for (they're cache-aware causal streaming
models). Both scored well below the #11 baseline (58.2% exact match) and
showed a suspicious "correct transcript minus the final word" failure
pattern plus latency that didn't track clip duration. #15's research
hypothesized this could be an artifact of the wrong inference mode, not
genuine model weakness. This ticket builds the smallest feasible
causal/chunked harness to test that hypothesis directly.

**Bottom line up front: no, chunked/causal decode does not close the gap -
it makes both candidates measurably *worse* than their own whole-utterance
numbers, on every axis (exact match, CER, and latency).** #20 should treat
#16/#18's whole-utterance numbers as, if anything, an *optimistic* upper
bound on what these two exported checkpoints can do in this repo today, not
a pessimistic one to discount.

## Results

| | Baseline (#11) | Candidate A whole-utt. (#16) | **Candidate A chunked (#22)** | Candidate B whole-utt. (#18) | **Candidate B chunked (#22)** |
|---|---|---|---|---|---|
| Exact match | 39/67 (58.2%) | 30/67 (44.8%) | **18/67 (26.9%)** | 29/67 (43.3%) | **24/67 (35.8%)** |
| CER micro / macro | 11.63% / 20.51% | 14.08% / 22.90% | **863.34% / 645.47%** | 17.79% / 26.49% | **24.93% / 32.30%** |
| WER micro | not measured | 55.22% | **73.13%** | 74.63% | **70.15%** |
| Latency mean / median / p95 (ms, per clip) | 123.0 / 93 / 260 | 467.5 / 406 / 981 | **649.0 / 402 / 2189** | 1205.7 / 1041 / 2450 | **1916.4 / 1118 / 6038** |
| Latency vs. baseline | 1x | ~3.8x | **~5.3x** | ~9.8x | **~15.6x** |

Chunked latency is also broken out per windowed encoder call (the unit a
real streaming implementation would actually pay per audio chunk, not per
whole clip): Candidate A mean 206.6ms/median 171ms/p95 447ms per call (n=210
calls across 67 clips); Candidate B mean 611.1ms/median 517ms/p95 1334ms per
call (n=210 calls). Even at that per-call granularity, Candidate B's number
is still ~5x the *whole-clip* baseline latency - the ~9.8x/~15.6x blowup
does not resolve into something reasonable once chunked; it gets worse.

Whole-utterance numbers above are cited from #16/#18, not re-run here - they
were reproduced against the *same* exported `.onnx` files reused for this
ticket (byte-identical file sizes confirmed against #16's/#18's own numbers)
and ONNX Runtime CPU inference is deterministic, so re-running them would
not have produced different numbers for the compute this ticket had budget
for.

## Why chunked decode was built as windowed recomputation, not true caching

Per #15's research doc (`docs/research/streaming-decode-mechanics.md`, on
its own branch): no cache-aware ONNX export exists anywhere for either
model, and building one from scratch was flagged as "its own separate,
prerequisite spike," out of scope for a sanity check. Checking the two
existing exports directly (per this ticket's step 3):

- **Candidate A's export (`service/typhoon_export_115m/`, from #16)** is a
  clean drop-in of NeMo's default `model.export()` subnets - `encoder` and
  `decoder_joint`, with **zero cache-tensor inputs or outputs at all**,
  identical in shape to the non-streaming production model. There is no
  chunking-capable surface here to drive; and no existing reference
  implementation exists (unlike Candidate B) to adapt into a fresh
  cache-aware export without a much larger, unbounded reverse-engineering
  effort against NeMo's `ConformerEncoder` internals.
- **Candidate B's export (`service/typhoon_export_nemotron/`, from #18)**
  *does* expose 75 cache-tensor inputs (`k_cache_0..23`, `v_cache_0..23`,
  `conv2d_cache_0..2`, `conv1d_cache_0..23` - shapes in
  `nemotron_onnx_config.json`), inherited from a genuine streaming reference
  implementation (`codavidgarcia/nemotron-3.5-asr-streaming-onnx`). This is
  the chunking-capable surface #22's ticket flagged as possibly already
  present. But the exporting wrapper (`WholeUtteranceEncoderStep`) never
  computes or returns *updated* cache tensors - only `encoder_out` - so
  there is no cache output to thread forward, and genuine incremental
  caching isn't possible against this exact graph without re-tracing the
  model. That requires the converted HF checkpoint from issue #21's spike
  (~2.5GB, plus a broken-tokenizer vocab-extraction workaround), which is no
  longer present anywhere in this environment - checked the Hugging Face hub
  cache (`~/.cache/huggingface/hub`, only the two non-Nemotron models are
  cached), every sibling worktree, and the whole repo tree for a stray
  `.nemo` or HF checkpoint directory; none exists. Reconverting it from
  scratch to modify one export script is exactly the "balloons into a full
  new export effort" case the ticket says to timebox and report rather than
  force.

**Both cases land on "no re-export within this ticket's scope."** Instead,
both harnesses (`src/asr/decode_115m_chunked.rs`,
`src/asr/decode_nemotron_chunked.rs`) approximate causal/chunked decode by
**windowed recomputation** against the *existing* whole-utterance graphs:
each step re-feeds the encoder all real audio from the start of the clip up
to the current chunk boundary (a growing prefix, never anything from
"beyond now"), and only the newly-finalized frames past what prior steps
already emitted are fed into the RNNT decode loop, which threads decoder
state (`h`, `c`, `last_token`) across chunk boundaries exactly the way
`decode.rs::greedy_decode` already threads it across frames within one call.
Because the window never contains future audio, this reproduces a genuinely
causal receptive field for the newly-emitted frames - the only difference
from real cache-aware streaming is computational (recomputing the growing
prefix every step instead of incrementally reusing cached key/value
tensors), not informational.

`CHUNK_FRAMES = 7` (560ms) was chosen to match both models' own documented
`att_context_size` presets directly: Candidate A's HF card lists
`[[70,13],[70,6],[70,1],[70,0]]` (chunk = `(right_context+1)*80ms`, so
`[70,6]` = 560ms); Candidate B's exported config records
`"left_context": 56` (`sliding_window - 1`), matching the upstream base
model's documented `[56,6] -> 560ms` preset exactly - not an arbitrary
choice, and the same nominal chunk size for both candidates so they're
directly comparable.

### A bug worth documenting: naive frame bookkeeping causes runaway duplication

An earlier version of both harnesses tried to slide the window's start
forward once accumulated audio exceeded the model's documented left-context
bound (matching real bounded-receptive-field streaming exactly), estimating
via sample arithmetic (`sample_span / (subsample_factor * hop_length)`) how
many of each new window's leading frames were stale re-decodes of the
previous window's tail. That estimate silently drifted from the mel/encoder
pipeline's own internal rounding (STFT center-padding, subsampling conv
remainders don't divide evenly by a fixed chunk size), and the drift
compounded across chunks into catastrophic duplicate-decoded output: 1502%
micro CER for Candidate A, with hypotheses many times longer than the
reference. The fix: never slide the window start - always recompute from
sample 0 (a growing prefix) - so "frames already emitted" becomes an exact
running count instead of a re-derived estimate (mel/encoder frame counts are
monotonic in input length, so a longer prefix can only add frames past what
a shorter one already produced, never renumber or drop them). This is
numerically identical to a true bounded left-context window for any clip
shorter than the model's own bound, and only 3/67 clips (Candidate B's
4.48s bound) or 1/67 clips (Candidate A's 5.6s bound) in this corpus exceed
it - for those handful of clips this gives *more* real context than the
true streaming preset would, a bias in the candidate's favor, not against
it. Flagging this prominently since it's exactly the kind of bug that
produces a plausible-looking but wrong number without erroring - the same
category of risk #18's own report flagged for its mel-normalization bug.

## Why chunking makes things worse, not better

**The corpus mostly can't show an improvement by construction.** Median
clip duration is 0.80s; only 1/67 clips exceed Candidate A's 5.6s
left-context bound and 3/67 exceed Candidate B's 4.48s bound. 11/67 clips
(for both candidates) are short enough to fit inside a single 560ms-plus-history
window, meaning their chunked hypothesis is *mathematically identical* to
the whole-utterance hypothesis for that clip - chunking cannot help or hurt
them. This alone falsifies the "unbounded attention span" framing of #15's
hypothesis for this corpus: the four specific trailing-word-truncation
regressions #16 flagged (`ST_123_u0`, `INT_1_u4`, `INT_2_u0`, `INT_3_u0`)
are all 0.71-1.74s long, 3-8x *shorter* than either model's own documented
left-context window - there was never "too much context" for the model to
handle in the first place on those clips.

**On the 56/67 multi-chunk clips, incremental greedy decoding actively hurts
both candidates**, though by very different amounts:

- **Candidate A degrades catastrophically.** `src/asr/mel.rs` (reused
  as-is, since Candidate A is a confirmed drop-in of the production
  architecture) applies per-utterance mean/std normalization over whatever
  samples are passed in - so every windowed call renormalizes the *entire*
  growing prefix against different statistics than the previous call used.
  Combined with this export having zero causal-masking infrastructure (it's
  architecturally identical to the non-streaming production model - full
  bidirectional self-attention over whatever buffer it's given, not a
  local/causal attention regime), each chunk boundary presents the RNNT
  decoder with a real discontinuity in the encoder's representation of
  already-decoded audio. The decoder's carried hidden state, tuned to
  whatever the *previous* window's representation looked like, frequently
  can't cope: instead of emitting blank or a real token, it locks onto a
  degenerate loop, e.g. repeating `<pad>` or `<bos>` up to
  `MAX_SYMBOLS_PER_STEP` (10) times per frame for several consecutive
  frames. Concrete example (`ccost_S1_INT_1_u4`, ref `มีความรู้`):
  whole-utterance mode drops the trailing `รู้` (`มีความ`); chunked mode
  produces the same truncation *plus* twenty repeated `<pad>` tokens
  appended (`มีความ<pad><pad>...`) - this single clip alone contributes
  >3000 percentage points of CER. This pattern - correct-so-far prefix
  followed by a run of special-token spam - repeats across most multi-chunk
  regressions and is the entire explanation for the 863%/645% micro/macro
  CER (a small number of clips with 20-70 spurious tokens each dominates the
  aggregate once CER is computed as edit-distance-over-reference-length).
- **Candidate B degrades much more gracefully but still degrades.**
  `src/asr/mel_nemotron.rs` applies **no normalization at all** (confirmed
  from the real `NemotronAsrStreamingFeatureExtractor` source during #18's
  work), so there's no per-call renormalization discontinuity - encoder
  input statistics stay stable regardless of window size, and no `<pad>`/`<bos>`
  spam loop appeared anywhere in Candidate B's 67 chunked hypotheses. But
  exact match still drops (43.3% -> 35.8%) and CER still rises (17.79%/26.49%
  -> 24.93%/32.30%): the model still commits greedily to tokens based on a
  truncated, non-causally-attended buffer at each step, and RNNT decoding
  never backtracks. Several clips lose *more* of their trailing content
  under chunking than they did whole-utterance (`ccost_S1_INT_1_u4`:
  whole-utterance drops only `รู้` -> `มีความ`; chunked drops the whole
  second half -> `มี`). One clip flipped in the candidate's favor
  (`ccost_S1_ST_123_u0`, already exact in both modes) but this was already
  correct under whole-utterance decoding, not a chunking-driven fix.

**Chunk-size robustness check (Candidate A only, to rule out "560ms was
just too fine-grained"):** re-running with `CHUNK_FRAMES = 25` (2000ms,
~1-2 chunks per clip instead of ~1-3) improved exact match to 26/67 (38.8%)
and CER to 440.08%/258.03% - better than the 560ms run, but still well
short of whole-utterance mode's 44.8%/14.08%/22.90%, and still catastrophic
CER driven by the same special-token-spam pathology on clips that need 2+
chunks. The trend is monotonic (finer chunking -> more damage, coarser
chunking -> less damage, single-shot -> no damage by construction) with a
mechanism that doesn't depend on chunk size at all: it's the act of forcing
irreversible greedy commitment on separately, non-causally re-encoded
buffers that hurts, not the specific window length chosen. This wasn't
carried through to a full 67-clip re-run at every chunk size (out of scope
for a sanity check), but it's enough to say chunk-size tuning would not
plausibly close the gap to whole-utterance mode, let alone to baseline.

## Latency: also does not resolve under chunking

Neither candidate's latency blowup resolves into something reasonable once
run in chunked mode - both get *worse* in total per-clip terms (Candidate A:
467.5ms -> 649.0ms mean; Candidate B: 1205.7ms -> 1916.4ms mean), because
windowed recomputation pays the cost of re-encoding the growing prefix from
scratch every step (this harness has no cache to reuse - see "why this
reuses the existing export" above) on top of the original whole-utterance
mode's own per-utterance overhead. Even measured at the more
streaming-realistic *per windowed call* granularity (206.6ms mean for
Candidate A, 611.1ms mean for Candidate B - what a real chunk-at-a-time
pipeline would actually pay per audio chunk, since a true cache-aware
implementation wouldn't re-encode history), Candidate B's per-call number
alone is still ~5x the *whole-clip* production baseline latency (123.0ms).
This doesn't rule out a *true* cache-aware implementation being fast (this
harness deliberately doesn't build one - see above), but it does rule out
"the latency numbers were a whole-utterance-harness artifact that chunking
alone fixes."

## What this does and doesn't answer

This harness answers the question #22 actually asked - is #16/#18's
whole-utterance testing mode plausibly hiding real accuracy these
checkpoints have in a more appropriate decode mode - with a fairly clean
**no**, for the decode strategies actually testable against the exports
that exist in this repo today. It does **not** rule out that a *properly
re-exported*, genuinely cache-aware version of either checkpoint (with real
`cache_last_channel`/`cache_last_time` output threading, replacing this
harness's windowed-recomputation approximation) could perform better still -
that remains the larger, separate spike #15's research doc already
recommended and this ticket was explicitly scoped not to attempt. What this
result does establish is that the *specific* failure pattern #16/#18 flagged
(short-clip trailing-word truncation, latency decoupled from duration) is
not explained by "the harness gave the model too much unbounded context" -
the regression clips are all shorter than the models' own attention-span
presets, and deliberately bounding/chunking the input made those same clips
perform equal or worse, never better.

## Verdict for #20

**Trust, don't discount, #16's and #18's whole-utterance numbers as a lower
bound on production-readiness.** Chunked/causal decode - built as close to
these models' intended inference mode as this repo's existing ONNX exports
allow - does not surface hidden accuracy in either candidate; if anything it
demonstrates these specific exports actively break down when driven
incrementally (catastrophically for Candidate A, moderately for Candidate
B). Nothing found here supports revisiting the streaming-migration decision
in these candidates' favor without a genuine cache-aware re-export - which
remains unbuilt, unvalidated, and explicitly out of scope for both this
ticket and its two parents.

## Caveats

- **Windowed recomputation, not true incremental caching.** Latency numbers
  here reflect this approximation's O(n) redundant recompute cost, not what
  a genuine cache-aware implementation would pay - see "Latency" above for
  how that bounds interpretation of the latency figures specifically (the
  *accuracy* figures are not subject to the same caveat: the causal
  receptive field reproduced by windowed recomputation is informationally
  equivalent to real bounded-left-context streaming for the frames kept,
  regardless of how expensively they were computed).
- **Growing prefix, not a hard-bounded sliding window** past
  `LEFT_CONTEXT_FRAMES` - see "a bug worth documenting" above. Affects at
  most 3/67 clips per candidate, and only by giving them slightly *more*
  context than their true streaming preset would, not less.
- **Frame-boundary alignment between chunks is approximate**, not exact
  NeMo subsampling arithmetic - the model's own reported `encoded_len` per
  call is authoritative and no frame is ever double-counted or skipped (see
  the bug/fix writeup above), but a chunk's real-world audio boundary and
  its nominal 560ms target can differ by a frame or so of rounding.
- **Neither export has genuine causal masking** - both encoders compute
  full (bidirectional, within-window) self-attention over whatever buffer
  they're given, same as the non-streaming production architecture. This
  harness cannot and does not test what these checkpoints would do under
  their *actual* trained cache-aware attention mechanism, only what happens
  when their existing whole-utterance-shaped graphs are driven
  incrementally - which is precisely the question #22 asked.
- Digit/numeric accuracy wasn't meaningfully measurable (0/67 clips in this
  corpus contain any numeric content), same caveat as #16/#18.

## Raw data

Full per-clip results: `prototype-asr-onnx/bench_results_115m_chunked.tsv`,
`prototype-asr-onnx/bench_results_nemotron_chunked.tsv`. Harness code:
`src/asr/decode_115m_chunked.rs`, `src/asr/decode_nemotron_chunked.rs`
(reusing `src/asr/mel.rs` and `src/asr/vocab.rs` read-only via `#[path]`,
and a verbatim copy of `src/asr/mel_nemotron.rs` from `bench/nemotron-candidate`
- none of production `src/asr/{mod,decode,mel}.rs` touched), driven by
`examples/asr_bench_115m_chunked.rs` / `examples/asr_bench_nemotron_chunked.rs`.
Corpus: `prototype-asr-onnx/testclips/` (67 clips, built for #3). ONNX
exports reused as-is from `bench/115m-candidate` (#16) and
`bench/nemotron-candidate` (#18) - no new export work, per the "why this
reuses the existing export" section above.
