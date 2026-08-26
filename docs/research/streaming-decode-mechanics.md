# Cache-aware streaming FastConformer-Transducer: mechanics and what it would take here

Research ticket: issue #15. Question: how do `typhoon-ai/typhoon-asr-streaming-115m` and
`typhoon-ai/typhoon-asr-streaming-nemotron-0.6b` (cache-aware streaming FastConformer-Transducer
models) actually consume audio incrementally, and what would change in this repo's pipeline to
run true incremental decode instead of today's whole-utterance-then-decode-once approach.

> **Branch note:** this file was written on a branch cut from the local `main` tip
> (`a77920c`, "Remove Python ASR fallback entirely"), not from `origin/main`. At research time
> `origin/main` on GitHub was still pinned to the pre-migration commit `d5f52c3` (predates
> `src/asr.rs` entirely) — evidently the in-process-ASR commits landed locally but were never
> pushed. Basing this doc on the stale remote would have meant citing source files
> (`src/asr/decode.rs`, `src/asr.rs`) that don't exist there. Worth reconciling before merge.

## 0. What this repo does today (read first, per the ticket)

- `src/vad.rs::Segmenter::push` (`src/vad.rs:44`) feeds 512-sample (32 ms) chunks to Silero VAD
  one at a time (`src/vad.rs:47-54`, `process_chunk` at `src/vad.rs:56`). It buffers samples into
  `self.current` while `in_speech` is true (`src/vad.rs:78`) and only returns a value from
  `finalize()` (`src/vad.rs:95`) once `silence_chunks >= END_SILENCE_CHUNKS` (12 chunks ≈ 384 ms,
  `src/vad.rs:8`) or the 20 s hard cap is hit (`src/vad.rs:11`, `src/vad.rs:86`). Until then,
  `push` returns an empty `Vec` — **no partial audio ever leaves the segmenter**.
- `src/worker.rs::run`'s main loop (`src/worker.rs:143`) only calls `handle()` (`src/worker.rs:172`)
  once a *complete* utterance vector comes back from `segmenter.push`.
- `src/asr.rs::TyphoonAsr::transcribe(&self, samples: &[f32]) -> Result<String>` (`src/asr.rs:91`)
  is one-shot: `mel::extract(samples)` (`src/asr.rs:97`) runs the full mel-spectrogram over the
  entire buffered utterance at once, `run_encoder` (`src/asr.rs:107`) sends the whole
  `[1, 80, n_frames]` tensor through the encoder ONNX session in a single `session.run(...)` call
  (`src/asr.rs:113-120`) with no cache/state inputs at all — the encoder's `ort::inputs!` are just
  `audio_signal` and `length` (`src/asr.rs:115-118`). There is no hidden state carried *into* this
  call and nothing is threaded *out* of it into a later call.
- `run_decode` (`src/asr.rs:133`) then runs `decode::greedy_decode` (`src/asr.rs:173`,
  `src/asr/decode.rs:20`) over the **entire already-computed** encoder output
  (`n_frames = encoded_len`, the whole utterance's frame count, `src/asr.rs:173`). Inside
  `greedy_decode`, the decoder/joint hidden state `(h, c)` (`src/asr/decode.rs:26-27`,
  `HIDDEN_DIM = 640`, `src/asr.rs:48`) *does* persist across frames within that one call — this is
  real RNNT statefulness — but the whole loop is a single synchronous function that only returns
  after walking every frame of the complete utterance (`src/asr/decode.rs:32-51`) and hands back
  one final `Vec<i64>` of tokens, never intermediate ones.
- Net: today's "streaming" is streaming only in the audio *capture* sense (`src/audio.rs` +
  `StreamResampler`) and in the VAD's own frame-by-frame chunking. The ASR model itself sees
  audio exactly once, as a whole clip, with a hand-rolled encoder call that has no notion of
  cache tensors at all. This matches the CLAUDE.md description: "no incremental/partial decoding
  today."

## (a) Cache state that must persist between chunk calls

Sources, in order of authority: the NeMo cache-aware streaming inference script and encoder
module (primary implementation), the Stateful Conformer paper (design rationale), and both
models' HF model cards (concrete parameter values for these specific checkpoints).

**Two encoder-side cache tensors, per NeMo's `ConformerEncoder`:**

- `cache_last_channel` — shape `(num_layers, batch, last_channel_cache_size, d_model)`,
  NeuralType axes `('D', 'B', 'T', 'D')` per the module's `input_types` property. This is the
  self-attention context cache: for each of the encoder's conformer layers, the key/value context
  from the last `last_channel_cache_size` frames (= `att_context_size[0]`, the left-context frame
  count) is carried forward so the next chunk's self-attention can attend to the recent past
  without recomputing it.
  (Source: `https://raw.githubusercontent.com/NVIDIA-NeMo/NeMo/main/nemo/collections/asr/modules/conformer_encoder.py`,
  `get_initial_cache_state` / `setup_streaming_params` / `input_types`, fetched during this
  research.)
- `cache_last_time` — shape `(num_layers, batch, d_model, last_time_cache_size)`, axes
  `('D', 'B', 'D', 'T')`. This is the causal-convolution cache: each conformer block's depthwise
  conv needs a few frames of left padding from the previous chunk instead of zero-padding, which
  is what makes the conv causal/streamable at all. Size is fixed by the conv kernel width (a
  constant per architecture, not user-tunable).
  (Same source as above.)
- `cache_last_channel_len` — an int(-like) tensor per batch item tracking how many valid frames
  are actually in the `cache_last_channel` slot (relevant at start-of-utterance when the cache
  hasn't filled up yet, and for handling variable-length batches). Returned/threaded alongside
  the two tensors above.
  (Source: `speech_to_text_cache_aware_streaming_infer.py`, `get_initial_cache_state(batch_size=...)`
  and the `conformer_stream_step(...)` call signature, `https://raw.githubusercontent.com/NVIDIA-NeMo/NeMo/main/examples/asr/asr_cache_aware_streaming/speech_to_text_cache_aware_streaming_infer.py`.)

**Concrete sizing, for these two specific models, as far as verifiable:**

- Both Typhoon streaming models' cards state the latency knob is `chunk_size × 80 ms`, with
  latency set via `att_context_size` (a `[left, right]` pair in 80 ms-frame units). The 115M
  model's card lists four presets: `[[70,13],[70,6],[70,1],[70,0]]` (left context always 70
  frames = 5.6 s). The Nemotron-based model's own upstream base card
  (`nvidia/nemotron-3.5-asr-streaming-0.6b`) documents the analogous mapping explicitly:
  `[56,0]`→80 ms chunk, `[56,1]`→160 ms, `[56,3]`→320 ms, `[56,6]`→560 ms, `[56,13]`→1120 ms —
  i.e. **left context = 56 frames = 4.48 s** for that base model. (Whether the Typhoon-finetuned
  0.6B checkpoint keeps 56 or was retrained with a different left-context wasn't independently
  confirmed — the Typhoon card doesn't restate the exact left-context frame count, only "chunk_size
  × 80 ms → 1040/480/80 ms" latencies, which are close to but not identical to the base model's
  1120/... series; this discrepancy is unresolved and worth checking directly against the
  `.nemo` config before implementation.)
  (Sources: `hf://models/typhoon-ai/typhoon-asr-streaming-115m/README.md`,
  `hf://models/typhoon-ai/typhoon-asr-streaming-nemotron-0.6b/README.md`,
  `hf://models/nvidia/nemotron-3.5-asr-streaming-0.6b/README.md`, all fetched via HF MCP during
  this research.)
- Architecture parameters needed to actually compute cache tensor byte sizes: the 115M model is
  a warm-started + fine-tuned copy of `scb10x/typhoon-asr-realtime` (per its own README: "every
  weight copied as a warm start... causal convolutions + chunked limited-context attention
  swapped in"), which is the *same base model already running in this repo* — `src/asr.rs:47`
  hard-codes `ENCODER_DIM: usize = 512` for it. So `d_model = 512` for the 115M streaming variant
  is a reasonable, but not independently re-confirmed, carry-over (the causal-conv/chunked-attn
  swap changes *how* attention/conv run, not the encoder's hidden width). Its `scb10x` parent
  README further states it's built on `nvidia/stt_en_fastconformer_transducer_large`, NeMo's
  standard "Large" FastConformer config (17 conformer layers is the well-known NeMo default for
  that config size, but this wasn't re-verified against a config file in this pass — flagged as
  unconfirmed).
- For the 0.6B Nemotron-based model, the upstream `nvidia/nemotron-3.5-asr-streaming-0.6b` model
  card (`config.json` present in that repo, README read directly) states explicitly: **24 encoder
  layers**, encoder output `d_model = 1024` (stated in the architecture section: "FastConformer
  encoder processes audio into an acoustic embedding of shape (D=1024, T)"). Whether the
  Typhoon-finetuned 0.6B keeps exactly these dimensions (very likely, since Typhoon's README says
  it only extends the tokenizer and fine-tunes, not re-architects) wasn't independently
  re-confirmed against that specific `.nemo`'s internal config (the `.nemo` is a tarball; HF's
  filesystem tool cannot list/cat inside an LFS tarball, only the outer repo file list).
  (Source: `hf://models/nvidia/nemotron-3.5-asr-streaming-0.6b/README.md`, model-architecture
  section, fetched via HF MCP.)

**Back-of-envelope cache memory, using the numbers above (fp32, batch=1) — illustrative, not
independently verified against the actual `.nemo` configs:**

- 115M model (assuming 17 layers, d_model 512, left-context 70 frames, conv cache width on the
  order of a few frames, e.g. 8 — kernel-size dependent, not confirmed):
  `cache_last_channel`: 17 × 1 × 70 × 512 × 4 bytes ≈ **2.4 MB**.
  `cache_last_time`: 17 × 1 × 512 × 8 × 4 bytes ≈ **0.28 MB**.
  Total ≈ low single-digit MB — trivial next to the ~480 MB of ONNX weights this repo already
  ships (CLAUDE.md, "Generating the ASR model files").
- 0.6B model (24 layers, d_model 1024, left-context 56 frames):
  `cache_last_channel`: 24 × 1 × 56 × 1024 × 4 bytes ≈ **5.5 MB**.
  `cache_last_time`: similarly small (conv-kernel-bounded).
  Still trivial in absolute terms, though ~2× the 115M model's cache and on top of a much bigger
  (2.5 GB `.nemo`, per the HF file listing) weight set.
- **Per-chunk compute cost**: neither model card gives a per-chunk FLOP count, but both give
  batch-1 RTFx on an H100 (115M: RTF 0.020 ≈ 50× real-time at the 1040 ms chunk setting; 0.6B:
  RTF 0.024 ≈ 42× real-time). These numbers are for the *reference NeMo/PyTorch GPU path on an
  H100*, not for a CPU ONNX Runtime path like this repo's — they establish only that per-chunk
  compute is designed to be cheap relative to chunk duration (i.e. cache-aware streaming avoids
  the "reprocess the growing buffer from scratch" cost that naive buffered streaming has), not an
  absolute number usable for this repo's Windows/CPU deployment. Extrapolating to this repo's
  actual hardware would need a real benchmark once an ONNX export exists.
  (Sources: both Typhoon model cards' "RTF (batch-1, H100 @1040ms)" rows.)

**Decoder/joint (RNNT prediction network) state:** unlike this repo's already-existing
`(h, c)` LSTM-state pair threaded explicitly through `decode::greedy_decode`
(`src/asr/decode.rs:26-27`, `run_decode`'s closure at `src/asr.rs:134-171`), NeMo's own streaming
step does **not** expose the prediction-network hidden state as a separate tensor pair at the
`conformer_stream_step` call boundary. Per the NeMo `ASRModuleMixin.conformer_stream_step` source
(`nemo/collections/asr/parts/mixins/mixins.py`, read directly for this research): for RNNT, the
per-chunk encoder output is handed to `self.decoding.rnnt_decoder_predictions_tensor(...)` along
with a `previous_hypotheses` argument, and the updated `Hypothesis` objects (which carry the
prediction-network's `dec_state` — NeMo's own greedy RNNT decoding keeps decoder LSTM state
attached to the `Hypothesis` object it returns, the same object family this repo's decode loop
was ported from per `src/asr/decode.rs:1-7`'s attribution comment) are threaded back in as
`previous_hypotheses` on the next call. So structurally it's the same information this repo
already carries (`h`, `c` per `src/asr/decode.rs:26-27`) — NeMo just bundles it inside a
higher-level hypothesis object instead of two bare tensors. No extra decoder-state cost beyond
what this repo already pays per utterance; the difference is *when* it gets reset (see below),
not its size (`HIDDEN_DIM = 640`, unchanged unless the streaming checkpoint's prediction network
was resized, which was not indicated by any source found).

## (b) VAD's role under real streaming

**Finding: VAD does not become redundant — its job shifts from "gate audio into the model" to
"decide utterance/session boundaries for finalization and downstream consumption," and NeMo's
own reference tooling does not replace it.**

Evidence, not intuition:

- The NeMo reference script (`speech_to_text_cache_aware_streaming_infer.py`) does not perform
  any voice-activity detection or endpointing at all. It drives the streaming loop off a
  `CacheAwareStreamingAudioBuffer` fed a pre-existing WAV file (or a manifest of files) —
  `is_buffer_empty()` returning `True` just means "we've fed every sample of a *known,
  already-fully-available* audio file," not "the speaker paused." Continuous cache-aware
  streaming without any external endpointing has no way to know an utterance is "done" versus
  "the speaker is still talking, mid-word" — it will keep accepting chunks forever until told to
  stop. (Source: the script's structure as retrieved via
  `https://raw.githubusercontent.com/NVIDIA-NeMo/NeMo/main/examples/asr/asr_cache_aware_streaming/speech_to_text_cache_aware_streaming_infer.py`.)
- NVIDIA ships **a separate, purpose-built model family for end-of-utterance detection** —
  `nvidia/parakeet_realtime_eou_120m-v1`, listed as a distinct sibling model in the
  `nemotron-3.5-asr-streaming-0.6b` README's "Explore more from NVIDIA" section — rather than
  building EOU into the streaming ASR model itself. That is direct evidence from NVIDIA's own
  model lineup that they treat "transcribe this chunk" and "decide the utterance/turn is over" as
  separable concerns, exactly the same separation this repo already has between `TyphoonAsr`
  (transcription) and `Segmenter` (endpointing). (Source:
  `hf://models/nvidia/nemotron-3.5-asr-streaming-0.6b/README.md`, "Explore more from NVIDIA"
  section.)
- The web-search summary of NeMo discussion #7010 and related docs confirms the batch API
  (`model.transcribe`) must not be interleaved with streaming calls because it "corrupts internal
  model state and causes subsequent streaming inference to become non-deterministic" — i.e. the
  cache-aware streaming state is a genuinely stateful *session* that something external has to
  own the lifecycle of (when to start a fresh cache, when to flush/reset it). That's exactly the
  role `Segmenter`'s `finalize()` (`src/vad.rs:95`) plays today for the whole-utterance flow: it
  decides when to reset (`self.vad.reset()`, `src/vad.rs:108`, and it zeroes `silence_chunks`/
  `speech_chunks`/`preroll`) and would need to play the analogous role for encoder cache state
  under streaming (reset `cache_last_channel`/`cache_last_time` to the same all-zero
  `get_initial_cache_state` at the same points it resets the Silero VAD internal state today).
- What *would* change: today `Segmenter::push` is the sole gate on whether `TyphoonAsr` ever runs
  at all (`src/worker.rs:143`, `handle()` only called on a completed `Vec<Vec<f32>>` item). Under
  true streaming, the ASR encoder could instead run continuously on every incoming chunk (feeding
  `cache_last_channel`/`cache_last_time` forward), and VAD's silence-timeout logic
  (`END_SILENCE_CHUNKS`, `src/vad.rs:8`) would move to being the trigger for (1) flushing/emitting
  the final chatbox line via `Vrc::chatbox` (`src/osc.rs`, called from `src/worker.rs:211`/`251`)
  and (2) resetting the encoder cache + decoder hypothesis state for the next utterance, rather
  than being the trigger for *starting* transcription. `MIN_SPEECH_CHUNKS` (`src/vad.rs:9`, the
  "ignore coughs/clicks" filter) and pre-roll (`src/vad.rs:10`, `PREROLL_CHUNKS`) still matter too
  — under streaming you'd still want to suppress spurious partial-transcript flicker from noise
  and still want some pre-speech context, though pre-roll's *purpose* changes: today it exists
  because the ASR model never sees audio before speech onset is detected; under streaming the
  encoder cache could in principle just keep running through silence (cheaply, given the RTF
  numbers above), so pre-roll would matter less for "don't clip the first phoneme" and more for
  cache warm-up cost/latency tradeoffs. This wasn't something a primary source addressed directly
  — it's a reasoned inference from the mechanics found, flagged as such.

## (c) Shape of a partial-transcript output stream

Today's seam is a single blocking call, one `Result` per utterance:

```rust
pub fn transcribe(&self, samples: &[f32]) -> Result<String>   // src/asr.rs:91
```

with `decode::greedy_decode` (`src/asr/decode.rs:20-53`) as a single non-yielding loop that walks
every encoder frame internally and returns one final `Vec<i64>`.

Structurally, per NeMo's own `conformer_stream_step` call contract (see (a) and (b) above), a true
incremental decode loop looks like a **per-chunk step function that returns a delta plus updated
state**, called repeatedly by the caller (the caller, i.e. `worker.rs`, drives the loop — it isn't
callback/iterator-internal in NeMo's own reference implementation; it's push-based, one call per
chunk of new audio). Concretely, mapped onto this repo's existing names:

- `TyphoonAsr::transcribe(&self, samples: &[f32]) -> Result<String>` (one-shot) would become
  something like `TyphoonAsr::step(&self, chunk: &[f32], state: &mut StreamState) -> Result<StepOutput>`,
  called once per fixed-size audio chunk (chunk size set by whichever `att_context_size`
  preset is chosen — e.g. 1040/480/80 ms per the 115M card, or the 1120/560/320/160/80 ms series
  per the Nemotron base card) rather than once per whole VAD-completed utterance.
- `StreamState` is new: it would own `cache_last_channel: Vec<f32>` and `cache_last_time: Vec<f32>`
  (encoder-side, reset at utterance boundaries per (b)) plus whatever this repo keeps for the
  decoder/joint side — most likely still the existing `h: Vec<f32>, c: Vec<f32>` pair from
  `decode::greedy_decode` (`src/asr/decode.rs:26-27`), just promoted from locals inside one
  function call to fields that survive across calls, plus `last_token: i64` (currently also a
  local, `src/asr/decode.rs:28`) and the accumulated `tokens: Vec<i64>` / decoded text so far.
- `decode::greedy_decode`'s signature
  (`pub fn greedy_decode(n_frames: usize, vocab_plus_blank: usize, hidden_dim: usize, mut joint_step: Box<JointStep<'_>>) -> anyhow::Result<Vec<i64>>`,
  `src/asr/decode.rs:20-25`) would need to change from "run to completion over `n_frames` and
  return all tokens" to something that can be *suspended* between chunks — either (i) an
  explicit `DecodeState` struct holding `h`, `c`, `last_token`, and a resumable frame cursor, with
  a `step(&mut self, new_frames_logits_source: JointStep) -> Result<Vec<i64>>` method that
  processes only the newly-available frames and returns the *delta* tokens emitted this call, or
  (ii) keep something like today's closure-based `JointStep` (`src/asr/decode.rs:18`) but make the
  outer loop (`for t in 0..n_frames`, `src/asr/decode.rs:32`) bounded to only the frames produced
  by the current chunk's encoder pass, with `h`/`c`/`last_token` passed in and returned rather than
  initialized to zero/`BLANK_INDEX` at the top of the function (`src/asr/decode.rs:26-28`).
- `worker.rs`'s consumption pattern changes from "one `handle()` call per completed
  `Vec<Vec<f32>>` utterance" (`src/worker.rs:143-145`) to something that calls the new `step()`
  on every audio chunk and gets back an incremental token/text delta it can push toward OSC
  immediately (for a live-updating chatbox line) or buffer until VAD-driven finalization (see
  (b)) produces the final text, close to how `Vrc::typing`/`Vrc::chatbox` (`src/worker.rs:185`,
  `211`, `251`) already gate on utterance-level events today. Whether VRChat's chatbox is even
  worth updating mid-utterance (OSC rate limits, readability of a rapidly-rewriting chatbox line)
  is a product decision this research doesn't resolve — flagged as an open question, not
  something found in any source.
- This is a structural sketch reasoned from the mechanics NeMo's own step function exposes
  (`conformer_stream_step`'s cache-in/cache-out/hypotheses-in/hypotheses-out contract, see (a));
  no source gives a literal Rust API to copy — there is no existing Rust cache-aware streaming
  ONNX inference implementation found anywhere in this research (see feasibility below).

## (d) Concrete pipeline changes needed

1. **`src/asr/decode.rs`**
   - Replace the single `greedy_decode(n_frames, ..., joint_step) -> Vec<i64>` free function with
     a stateful decoder: a `struct RnntStreamState { h: Vec<f32>, c: Vec<f32>, last_token: i64 }`
     (lifting `src/asr/decode.rs:26-28` out of the function body into fields), and a
     `decode_chunk(state: &mut RnntStreamState, n_new_frames, vocab_plus_blank, hidden_dim,
     joint_step) -> Result<Vec<i64>>` that runs the existing per-frame loop
     (`src/asr/decode.rs:32-51`, `MAX_SYMBOLS_PER_STEP` logic unchanged) only over the newly
     available frames, initializing from carried-over `state` instead of fresh zeros/`BLANK_INDEX`.
   - `BLANK_INDEX`/`MAX_SYMBOLS_PER_STEP` (`src/asr/decode.rs:12-13`) stay as-is — that part of the
     algorithm doesn't change under streaming, only its lifetime scope does.
   - The existing unit tests (`src/asr/decode.rs:67-151`) would need reworking since they
     construct all mock logits up front for `n_frames` in one call; they'd become tests of
     `decode_chunk` called 1+ times with state threaded through, checking the same blank/argmax/
     max-symbols/state-persistence invariants but across call boundaries instead of within one.
2. **`src/asr.rs`**
   - New ONNX I/O on the encoder session: `run_encoder` (`src/asr.rs:107-128`) currently calls
     `session.run(ort::inputs!["audio_signal" => ..., "length" => ...])` with no cache
     tensors. A cache-aware streaming ONNX export of the encoder needs additional named inputs/
     outputs for `cache_last_channel`, `cache_last_time`, and `cache_last_channel_len`
     (exact ONNX input/output names depend entirely on how the model gets exported — NeMo's own
     `.nemo`→ONNX export path for these specific streaming checkpoints was not found or verified
     in this research; see feasibility note below). `extract_named_tensor` (`src/asr.rs:30-40`)
     is already a reasonable pattern to reuse for pulling the updated cache tensors back out
     alongside `outputs`/`encoded_lengths` (`src/asr.rs:122-123`).
   - `TyphoonAsr::transcribe(&self, samples: &[f32]) -> Result<String>` (`src/asr.rs:91-105`)
     needs a streaming sibling, e.g. `TyphoonAsr::stream_step(&self, chunk: &[f32], state: &mut
     StreamState) -> Result<String>` (delta text) or `-> Result<Option<String>>`, calling a new
     `run_encoder_chunk` that threads cache tensors in/out instead of today's stateless
     `run_encoder` (`src/asr.rs:107`). Whether to keep the existing one-shot `transcribe` around
     (e.g. as a fallback/non-streaming mode, or for a "final re-decode the whole buffered
     utterance for best accuracy" pass — several streaming ASR deployments do exactly that, though
     no source in this research confirmed Typhoon's own recommendation either way) is an open
     design question.
   - `TyphoonAsr` (`struct TyphoonAsr`, `src/asr.rs:51-55`) holds `encoder: Mutex<Session>`,
     `decoder_joint: Mutex<Session>`. Streaming needs a *third* piece of state that's per-*stream*
     (per ongoing utterance / VAD session) rather than per-model: the encoder cache tensors and
     the `RnntStreamState` from (c). That's naturally owned by `worker.rs`/a new per-utterance
     `StreamState` struct, not by `TyphoonAsr` itself (which stays a shared, stateless-across-
     utterances model handle, same as today) — this keeps `TyphoonAsr::new()`'s existing
     "load once at worker-thread startup" contract (`src/asr.rs:63-85`) intact.
   - `HIDDEN_DIM = 640`, `ENCODER_DIM = 512`, `VOCAB_PLUS_BLANK = 2049` (`src/asr.rs:47-49`) are
     specific to the *currently loaded* non-streaming model files; a streaming model swap would
     need these re-derived from whichever streaming checkpoint's ONNX export is actually used
     (115M keeps `ENCODER_DIM = 512` most likely per (a); the 0.6B model would need
     `ENCODER_DIM = 1024` and probably a different `HIDDEN_DIM` for its prediction network, plus a
     much bigger vocab constant given its 15,135-token aggregate tokenizer per its README).
3. **`src/vad.rs`**
   - `Segmenter::push` (`src/vad.rs:44-54`) stops being the sole gate that produces audio for ASR
     at all; instead of returning `Vec<Vec<f32>>` (complete utterances) it would need to also
     surface intermediate chunk boundaries — e.g. changing `process_chunk`'s `Option<Vec<f32>>`
     return (`src/vad.rs:56`) into an enum like `ChunkEvent { Continue(chunk), Finalize(trailing_chunk) }`
     so the caller can feed every chunk to the streaming encoder continuously while still getting
     a distinct finalize signal at `silence_chunks >= END_SILENCE_CHUNKS` (`src/vad.rs:85-87`,
     unchanged threshold logic) to trigger cache reset + final chatbox flush per (b).
   - `finalize()`'s `self.vad.reset()` (`src/vad.rs:108`) already establishes the right pattern —
     a streaming `StreamState::reset()` (new encoder cache + `RnntStreamState`) would be called at
     the same point, from `worker.rs`.
   - `PREROLL_CHUNKS`/`MIN_SPEECH_CHUNKS`/`MAX_UTTER_SAMPLES` (`src/vad.rs:9-11`) tunables likely
     stay relevant in spirit (per (b)'s discussion) but their exact interaction with a
     continuously-running encoder cache is a design question, not something resolved by any
     source found here.
4. **`src/audio.rs`**
   - Least affected: it already delivers a continuous 16 kHz f32 stream via `StreamResampler`
     (`src/worker.rs:139`, `s16 = resampler.push(&batch)`) and `Segmenter::push` already consumes
     it in 512-sample chunks (`src/vad.rs:5`, `CHUNK = 512`). The streaming ASR chunk size (e.g.
     1040 ms / 16,640 samples, or 320 ms / 5,120 samples, depending on the chosen
     `att_context_size` preset) is a different, coarser granularity than the VAD's 32 ms chunk, so
     `worker.rs` (not `audio.rs`) would need a small buffering layer that accumulates VAD-chunk-
     sized audio into ASR-chunk-sized batches before calling `TyphoonAsr::stream_step`. No change
     to `audio.rs` itself appears necessary.
5. **`src/worker.rs`**
   - `run`'s main loop (`src/worker.rs:120-146`) and `handle()` (`src/worker.rs:172-283`) are
     built entirely around "one complete utterance in, one `(primary, secondary)` pair out,
     synchronously" — `handle()` calls `stt.transcribe(samples)` once (`src/worker.rs:188`) then
     immediately translates and pushes to OSC. Under streaming this becomes two concerns instead
     of one: (i) continuous per-chunk ASR calls updating a live partial transcript (and
     optionally a live-updating OSC chatbox line, per the open question in (c)), and (ii)
     VAD-finalize-triggered translation + final OSC push + log line + history update, reusing
     most of `handle()`'s existing tail (`src/worker.rs:233-283`) once a finalized transcript is
     available instead of receiving it as a ready-made return value from one `transcribe` call.

## Feasibility, effort, and risk

**What's genuinely new here, versus what's prior art in this repo:**

- This repo already has real prior art for exactly one hard part of this: a working
  ONNX-Runtime-based transducer greedy-decode loop with explicit LSTM state threading
  (`src/asr/decode.rs`, validated at 94% parity per its own doc comment), and a working
  mel-spectrogram-to-encoder-to-decoder ONNX pipeline (`src/asr.rs`). The *algorithmic* shape of
  streaming decode (frame loop, blank/max-symbols logic, state carried in `h`/`c`) is not new
  ground for this codebase — `decode::greedy_decode`'s core loop body is close to what a
  `decode_chunk` would need, just re-scoped.
- What's genuinely missing and **not yet de-risked at all**: (1) there is no existing ONNX export
  pipeline for either streaming model — this repo's `service/export_onnx.py` (per CLAUDE.md)
  exports the *non-streaming* `typhoon-asr-realtime` model; exporting a cache-aware streaming
  NeMo model to ONNX with `cache_last_channel`/`cache_last_time` as explicit graph inputs/outputs
  is a materially different export (NeMo's own export path for streaming models — whether
  `model.export(...)` on these classes already supports cache I/O out of the box, or needs a
  custom `forward` wrapper — was not confirmed in this research; no ONNX-exported artifact or
  export script for `typhoon-asr-streaming-115m`/`-nemotron-0.6b` was found anywhere, and both
  HF repos ship only `.nemo` checkpoints). (2) The 0.6B model is prompt-conditioned
  (`EncDecRNNTBPEModelWithPrompt`, requires `target_lang="th-TH"` per its README) — an additional
  input/conditioning mechanism this repo's current ONNX pipeline has no analog for at all. (3) No
  primary source found gives a literal reference implementation of cache-aware streaming ONNX
  Runtime inference in any language (Rust or otherwise) — every source found runs inference
  through NeMo/PyTorch directly (`conformer_stream_step` is a PyTorch-model method, not something
  that survives ONNX export as-is; the ONNX graph would just be "encoder forward with extra cache
  in/out tensors," and the `conformer_stream_step`-level orchestration — hypothesis threading,
  buffer management — would all need to be reimplemented in Rust from first principles, informed
  by but not copied from NeMo's Python).

**Verdict:** the *decode-loop and pipeline-wiring* half of this (item (c), (d) items 1-2's Rust
code changes) is a moderate, well-scoped extension of existing, already-validated code — this
repo has done exactly this kind of "port a NeMo decode algorithm to a hand-written Rust ONNX
loop" work once already (per `src/asr/decode.rs`'s and `src/asr.rs`'s doc comments, referencing
issue #3). The *model-export* half (getting a working cache-aware ONNX graph out of either
`.nemo` checkpoint, with correct cache tensor I/O and, for the 0.6B model, correct prompt
conditioning) is unproven groundwork with no existing reference to lean on in this repo or found
during this research, and is very likely the larger share of the total effort and the largest
source of risk — parity-testing a novel export (shapes, cache semantics, prompt handling) from
scratch, the way issue #3 already had to do once for the non-streaming model, but for a strictly
more complex model interface. Recommend treating "export one of these two models to ONNX with
verified cache I/O and confirm single-chunk-vs-cache-reset numerical parity against the NeMo
reference" as its own separate, prerequisite spike before committing to the Rust pipeline changes
in (d) — the Rust-side work is speculative until that spike proves the export path exists and is
tractable.
