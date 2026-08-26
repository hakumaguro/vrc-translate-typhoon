//! Causal/chunked decode harness for Candidate A (`typhoon-ai/typhoon-asr-streaming-115m`),
//! built for issue #22 (child of #12) to sanity-check whether #16's whole-utterance
//! benchmark numbers (44.8% exact match vs. the #11 baseline's 58.2%, ~3.8x latency)
//! are an artifact of running a cache-aware-streaming-tuned checkpoint through a
//! non-causal, whole-clip decode loop instead of the small-chunk mode it was
//! fine-tuned for.
//!
//! ## Why this reuses the *existing* (non-cache-aware) ONNX export
//!
//! `service/typhoon_export_115m/` (built for #16) is a clean drop-in export -
//! `model.export()`'s default `encoder`/`decoder_joint` subnets, with *no*
//! `cache_last_channel`/`cache_last_time` graph inputs at all (confirmed:
//! `list_export_subnets()` returned exactly `['encoder', 'decoder_joint']`,
//! same as the non-streaming production model - see `bench_115m.md`). There is
//! no existing reference implementation for a genuine cache-aware NeMo
//! ConformerEncoder ONNX export to adapt (unlike Nemotron's
//! `codavidgarcia/nemotron-3.5-asr-streaming-onnx` reference), and reverse
//! engineering NeMo's `conformer_stream_step` into a new custom export from
//! scratch is exactly the "own separate, prerequisite spike" #15's research
//! doc recommended *not* folding into a sanity-check ticket. Per #22's own
//! instructions, that's treated as out of scope here and reported as such.
//!
//! Instead, this approximates causal/chunked decode by **windowed
//! recomputation** against the existing whole-utterance graph: each step
//! re-feeds the encoder all real audio *up to and including* the current
//! chunk boundary (never anything from beyond "now") and keeps only the
//! output frames past the previous boundary, discarding the recomputed
//! prefix's frames. Because the window never contains audio from the future,
//! the newly-kept frames' encoder outputs are computed from a strictly
//! causal receptive field (only real preceding audio, zero lookahead) - the
//! difference from genuine cache-aware streaming is purely computational
//! (recomputing the growing prefix every step instead of incrementally
//! reusing cached key/value tensors for a *bounded* left-context window),
//! not informational.
//!
//! **Growing-prefix simplification, not a bounded sliding window:** an
//! earlier version of this file tried to slide the window's start forward
//! once accumulated audio exceeded `LEFT_CONTEXT_FRAMES` (matching real
//! cache-aware streaming's bounded receptive field exactly), estimating via
//! sample arithmetic how many of each new window's leading frames were
//! stale re-decodes of the previous window's tail. That estimate silently
//! drifted from the mel/encoder pipeline's own internal rounding
//! (center-padding, subsampling remainders), which don't divide evenly by a
//! fixed chunk size - across several chunks this compounded into massive
//! duplicate-decoded output (~1500% CER, runaway repetition). The fix used
//! here: never slide the window start - always recompute from sample 0 - so
//! "frames already emitted" is a simple, exactly-correct running count with
//! no estimation involved (mel/encoder frame counts are monotonic in input
//! length, so a longer prefix can only ever add frames past what a shorter
//! one already produced, never renumber or drop them). This is numerically
//! identical to a true bounded-left-context window for any clip shorter
//! than `LEFT_CONTEXT_FRAMES` - which is the vast majority of this corpus
//! (median clip 0.85s vs. this model's 5.6s bound; see
//! `bench_chunked_sanity_check.md` for exactly how many clips exceed it) -
//! and gives the handful of longer clips *more* real context than their
//! streaming preset would, a conservative bias in the candidate's favor, not
//! against it.
//!
//! `LEFT_CONTEXT_FRAMES = 70` (informational - not enforced, per the above)
//! and `CHUNK_FRAMES = 7` (560ms) match this model's own documented
//! `att_context_size` presets - `[[70,13],[70,6],[70,1],[70,0]]` per its HF
//! card (left context always 70 frames = 5.6s; `[70,6]` is the
//! `(6+1)*80ms = 560ms` preset) - not arbitrary choices, see #15's research.
//!
//! Additive, benchmark-only code - does NOT touch `src/asr/{mod,decode,mel}.rs`
//! (the validated production path). Pulled in by
//! `examples/asr_bench_115m_chunked.rs` via `#[path]`, mirroring how
//! `bench/115m-candidate`'s `asr_bench_115m.rs` pulls in `src/asr/mod.rs`.

use anyhow::{Context, Result};
use ort::session::builder::GraphOptimizationLevel;
use ort::session::{Session, SessionOutputs};
use ort::value::Tensor;
use std::path::Path;
use std::sync::Mutex;
use std::time::Instant;

#[path = "mel.rs"]
mod mel;
#[path = "vocab.rs"]
mod vocab;
use vocab::Vocab;

pub const ENCODER_DIM: usize = 512;
pub const HIDDEN_DIM: usize = 640;
pub const VOCAB_PLUS_BLANK: usize = 2049;
pub const BLANK_INDEX: i64 = 2048;
pub const MAX_SYMBOLS_PER_STEP: usize = 10;

/// Encoder frames of real left-context recomputed (and discarded) each step -
/// 70 frames = 5.6s, this model's documented left-context size at every
/// `att_context_size` latency preset.
pub const LEFT_CONTEXT_FRAMES: usize = 70;
/// New encoder frames finalized per step - 7 frames = 560ms, matching the
/// `[70,6]` preset (chunk = (right_context+1)*80ms = 7*80ms).
pub const CHUNK_FRAMES: usize = 7;
/// Encoder frames per mel/subsampling step (NeMo FastConformer's standard
/// dw_striding factor - 10ms mel hop x 8 = 80ms/encoder-frame, matching the
/// "chunk_size x 80ms" latency language throughout #15's research and this
/// model's own HF card). Only sizes how much raw audio each window covers -
/// the frame accounting below is self-correcting against whatever the model
/// actually reports as `encoded_len`, so an off-by-a-bit estimate here would
/// only shift window sizes slightly, not silently corrupt results.
pub const SUBSAMPLE_FACTOR: usize = 8;

fn ort_err<E: std::fmt::Display>(e: E) -> anyhow::Error {
    anyhow::anyhow!("{e}")
}

fn extract_named_tensor<'a, T: ort::tensor::PrimitiveTensorElementType>(
    outputs: &'a SessionOutputs<'_>,
    name: &str,
) -> Result<(&'a ort::tensor::Shape, &'a [T])> {
    outputs
        .get(name)
        .with_context(|| format!("ASR model output missing expected tensor {name:?}"))?
        .try_extract_tensor::<T>()
        .map_err(ort_err)
        .with_context(|| format!("reading ASR model output {name:?}"))
}

pub struct ChunkedAsr115m {
    encoder: Mutex<Session>,
    decoder_joint: Mutex<Session>,
    vocab: Vocab,
}

/// Decoder/joint state threaded across chunk boundaries - lifted out of
/// `src/asr/decode.rs::greedy_decode`'s locals (`h`, `c`, `last_token`) into
/// fields that survive multiple encoder calls, per #15's research doc
/// section (c)'s sketch of what a streaming decode state needs to carry.
struct DecodeState {
    h: Vec<f32>,
    c: Vec<f32>,
    last_token: i64,
    tokens: Vec<i64>,
}

impl DecodeState {
    fn new() -> Self {
        DecodeState { h: vec![0f32; HIDDEN_DIM], c: vec![0f32; HIDDEN_DIM], last_token: BLANK_INDEX, tokens: Vec::new() }
    }
}

/// Per-clip diagnostics: how many windowed encoder calls it took and how long
/// each one took, so the report can distinguish "chunked decode is slower
/// per-chunk-call but the sum is still faster/slower than one whole-utterance
/// call" from "chunking blew up total latency".
pub struct ChunkedResult {
    pub hypothesis: String,
    pub n_chunks: usize,
    pub chunk_ms: Vec<u128>,
}

impl ChunkedAsr115m {
    pub fn new(encoder_path: &Path, decoder_joint_path: &Path, vocab_path: &Path) -> Result<Self> {
        let vocab = Vocab::load(vocab_path)?;
        let encoder = load_session(encoder_path)?;
        let decoder_joint = load_session(decoder_joint_path)?;
        Ok(ChunkedAsr115m { encoder: Mutex::new(encoder), decoder_joint: Mutex::new(decoder_joint), vocab })
    }

    /// Causal/chunked transcription: drives the existing whole-utterance
    /// encoder graph over a sliding window (see module docs), threading RNNT
    /// decoder state across windows the same way `decode.rs::greedy_decode`
    /// threads it across frames within one call.
    pub fn transcribe_chunked(&self, samples: &[f32]) -> Result<ChunkedResult> {
        let total_samples = samples.len();
        let chunk_samples = CHUNK_FRAMES * SUBSAMPLE_FACTOR * mel::HOP_LENGTH;
        // NOTE: window_start is pinned to 0 (growing-prefix recomputation),
        // not slid forward by LEFT_CONTEXT_FRAMES - see the module docs'
        // "Growing-prefix simplification" note for why: sliding the window
        // start once accumulated audio exceeds the left-context bound
        // requires knowing exactly how many of a *new* window's frames
        // correspond to the previous window's already-decoded tail, and the
        // only way to get that number exactly right (rather than estimating
        // it from sample math, which drifted from the model's own internal
        // mel/subsampling rounding and caused catastrophic duplicate-decode
        // output - the ~1500% CER runaway seen before this fix) is to run a
        // second encoder call per step just to measure it, roughly doubling
        // cost. Given this corpus's clip lengths (median 0.85s, only ~5/67
        // clips exceed LEFT_CONTEXT_FRAMES's 4.48-5.6s bound), a
        // growing-prefix window is numerically identical to a true bounded
        // left-context window for the vast majority of clips, and gives the
        // longest few clips *more* real context than their streaming preset
        // would - if anything a conservative bias in the candidate's favor.

        let mut state = DecodeState::new();
        let mut cursor = 0usize;
        // Cumulative encoder frames already finalized/emitted across prior
        // steps - the authority on how many of *this* window's leading
        // output frames are stale re-decodes of already-handled audio, not
        // a fresh estimate from sample math each step. Using a fresh
        // per-step estimate (old_sample_span / frame_size) instead of this
        // running count was the initial version's bug: mel/encoder framing
        // has its own internal rounding (center-padding, subsampling conv
        // remainders) that doesn't divide evenly by a fixed chunk size, so
        // the estimate silently drifted from what was actually emitted,
        // re-decoding a frame or two of overlap every step - across many
        // chunks that compounds into massive duplicate output (the ~1500%
        // CER runaway-repetition seen before this fix).
        let mut frames_done = 0usize;
        let mut chunk_ms = Vec::new();

        if total_samples == 0 {
            return Ok(ChunkedResult { hypothesis: String::new(), n_chunks: 0, chunk_ms });
        }

        while cursor < total_samples {
            let chunk_end = (cursor + chunk_samples).min(total_samples);
            let window = &samples[0..chunk_end];

            let t0 = Instant::now();
            let (features, n_frames) = mel::extract(window);
            let (enc_out, encoded_len) = self.run_encoder(&features, n_frames)?;

            if encoded_len > 0 {
                let carried = frames_done.min(encoded_len);
                let new_frame_count = encoded_len - carried;
                if new_frame_count > 0 {
                    let new_slice = &enc_out[carried * ENCODER_DIM..encoded_len * ENCODER_DIM];
                    self.decode_new_frames(&mut state, new_slice, new_frame_count)?;
                }
                frames_done += new_frame_count;
            }
            chunk_ms.push(t0.elapsed().as_millis());

            cursor = chunk_end;
        }

        Ok(ChunkedResult { hypothesis: self.vocab.detokenize(&state.tokens), n_chunks: chunk_ms.len(), chunk_ms })
    }

    fn run_encoder(&self, features: &[f32], n_frames: usize) -> Result<(Vec<f32>, usize)> {
        let audio_signal = Tensor::from_array(([1usize, mel::N_MELS, n_frames], features.to_vec()))
            .context("building audio_signal tensor")?;
        let length = Tensor::from_array(([1usize], vec![n_frames as i64])).context("building length tensor")?;

        let mut session = self.encoder.lock().unwrap();
        let outputs = session
            .run(ort::inputs!["audio_signal" => audio_signal, "length" => length])
            .map_err(ort_err)
            .context("running ASR encoder")?;

        let (out_shape, out_data) = extract_named_tensor::<f32>(&outputs, "outputs")?;
        let (_len_shape, len_data) = extract_named_tensor::<i64>(&outputs, "encoded_lengths")?;
        anyhow::ensure!(out_shape.len() == 3, "unexpected encoder output rank {:?}", out_shape);
        let encoded_len = *len_data.first().context("encoder encoded_lengths output was empty")?;
        Ok((out_data.to_vec(), encoded_len as usize))
    }

    /// Runs the greedy RNNT loop (same algorithm as `decode.rs::greedy_decode`)
    /// over just this chunk's newly-finalized frames, seeded from and updating
    /// `state` in place so decoder state survives to the next chunk.
    fn decode_new_frames(&self, state: &mut DecodeState, encoder_outputs: &[f32], n_frames: usize) -> Result<()> {
        for t in 0..n_frames {
            let mut symbols_added = 0;
            loop {
                if symbols_added >= MAX_SYMBOLS_PER_STEP {
                    break;
                }
                let (logits_all_frames, new_h, new_c) =
                    self.joint_step(state.last_token, &state.h, &state.c, encoder_outputs, n_frames)?;
                let frame_logits = &logits_all_frames[t * VOCAB_PLUS_BLANK..(t + 1) * VOCAB_PLUS_BLANK];
                let (k, _v) = argmax(frame_logits);
                if k as i64 == BLANK_INDEX {
                    break;
                }
                state.tokens.push(k as i64);
                state.last_token = k as i64;
                state.h = new_h;
                state.c = new_c;
                symbols_added += 1;
            }
        }
        Ok(())
    }

    fn joint_step(
        &self,
        last_token: i64,
        h: &[f32],
        c: &[f32],
        encoder_outputs: &[f32],
        encoded_len: usize,
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        let encoder_outputs_t = Tensor::from_array(([1usize, ENCODER_DIM, encoded_len], encoder_outputs.to_vec()))
            .context("building encoder_outputs tensor")?;
        let targets =
            Tensor::from_array(([1usize, 1usize], vec![last_token as i32])).context("building targets tensor")?;
        let target_length = Tensor::from_array(([1usize], vec![1i32])).context("building target_length tensor")?;
        let input_states_1 =
            Tensor::from_array(([1usize, 1usize, HIDDEN_DIM], h.to_vec())).context("building input_states_1 tensor")?;
        let input_states_2 =
            Tensor::from_array(([1usize, 1usize, HIDDEN_DIM], c.to_vec())).context("building input_states_2 tensor")?;

        let mut session = self.decoder_joint.lock().unwrap();
        let outputs = session
            .run(ort::inputs![
                "encoder_outputs" => encoder_outputs_t,
                "targets" => targets,
                "target_length" => target_length,
                "input_states_1" => input_states_1,
                "input_states_2" => input_states_2,
            ])
            .map_err(ort_err)
            .context("running ASR decoder/joint")?;

        let (_shape, logits) = extract_named_tensor::<f32>(&outputs, "outputs")?;
        let (_h_shape, new_h) = extract_named_tensor::<f32>(&outputs, "output_states_1")?;
        let (_c_shape, new_c) = extract_named_tensor::<f32>(&outputs, "output_states_2")?;
        anyhow::ensure!(
            logits.len() == encoded_len * VOCAB_PLUS_BLANK,
            "unexpected joint output size {} for encoded_len {}",
            logits.len(),
            encoded_len
        );
        Ok((logits.to_vec(), new_h.to_vec(), new_c.to_vec()))
    }
}

fn argmax(xs: &[f32]) -> (usize, f32) {
    let mut best_i = 0;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in xs.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    (best_i, best_v)
}

fn load_session(path: &Path) -> Result<Session> {
    Session::builder()
        .map_err(ort_err)?
        .with_optimization_level(GraphOptimizationLevel::Level1)
        .map_err(ort_err)?
        .commit_from_file(path)
        .with_context(|| format!("loading ASR model {}", path.display()))
}
