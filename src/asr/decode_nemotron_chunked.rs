//! Causal/chunked decode harness for Candidate B
//! (`typhoon-ai/typhoon-asr-streaming-nemotron-0.6b`), built for issue #22
//! (child of #12) to sanity-check whether #18's whole-utterance benchmark
//! numbers (43.3% exact match vs. the #11 baseline's 58.2%, ~9.8x latency)
//! are an artifact of running a cache-aware-streaming-tuned checkpoint
//! through a non-causal, whole-clip decode loop.
//!
//! ## Why this reuses the *existing* export as-is
//!
//! `service/typhoon_export_nemotron/encoder_whole_utterance.onnx` (built for
//! #18, from `service/export_onnx_nemotron.py`) already exposes 75 cache
//! tensor *inputs* (`conv2d_cache_{0,1,2}`, `k_cache_0..23`, `v_cache_0..23`,
//! `conv1d_cache_0..23` - shapes/order in `nemotron_onnx_config.json`), taken
//! from a genuine streaming reference implementation
//! (`codavidgarcia/nemotron-3.5-asr-streaming-onnx`) - this *is* the
//! chunking-capable input surface #22's ticket flagged as possibly already
//! sitting there. But the wrapper (`WholeUtteranceEncoderStep` in
//! `export_onnx_nemotron.py`) never computes or returns *updated* cache
//! tensors - it only outputs `encoder_out`, and its `cache_mask` always
//! treats the cache slots as all-zero, first-chunk-only. There is no cache
//! *output* to thread forward, so real incremental (cached) streaming isn't
//! possible against this exact graph without re-tracing the model - which
//! requires the converted HF checkpoint (~2.5GB, from issue #21's spike) that
//! is no longer present on disk in this environment (checked: no cached
//! `.nemo` file, no HF checkpoint directory, anywhere under the user's HF
//! hub cache or this repo's worktrees). Re-running that checkpoint
//! conversion from scratch (a multi-step process that #21's own spike
//! doc flags as needing a broken-tokenizer workaround) to modify one export
//! script is exactly the "balloons into a full new export effort" case
//! #22's ticket says to timebox and report rather than force - see
//! `prototype-asr-onnx/bench_chunked_sanity_check.md`.
//!
//! Instead, this uses the same **windowed recomputation** approximation as
//! `decode_115m_chunked.rs` (see that file's module docs for the full
//! reasoning and for the duplicate-decode bug an earlier, sliding-window
//! version of this hit and how it was fixed): each step re-feeds the encoder
//! all real audio up to and including the current chunk boundary (a growing
//! prefix from sample 0, never a window sliding away from the start) with
//! all 75 cache inputs left at the zero the export always expects, and keeps
//! only the newly-finalized output frames past what prior steps already
//! emitted. Since the window never contains audio from beyond "now", this
//! reproduces a causal receptive field - the difference from genuine caching
//! is purely computational (redundant recomputation of the growing prefix
//! each step instead of incrementally reusing cached key/value tensors for a
//! *bounded* left-context window), not informational. This growing-prefix
//! approach is numerically identical to a true bounded-left-context window
//! for any clip shorter than `LEFT_CONTEXT_FRAMES` (4.48s) - most of this
//! corpus (median clip 0.85s) - and gives the few longer clips more real
//! context than their streaming preset would, a bias in the candidate's
//! favor, not against it.
//!
//! `LEFT_CONTEXT_FRAMES = 56` comes directly from this model's own exported
//! `nemotron_onnx_config.json` (`"left_context": 56`, i.e.
//! `encoder_config.sliding_window - 1`) - not a guess, though it is now
//! informational only (not enforced as a hard window bound, per the above).
//! `CHUNK_FRAMES = 7` (560ms) matches the upstream base model's documented
//! `[56,6] -> 560ms` `att_context_size` preset (chunk = (right_context+1)*80ms)
//! - the same preset family `decode_115m_chunked.rs` uses for its own model
//! (`[70,6] -> 560ms`), so both candidates are benchmarked at a directly
//! comparable nominal chunk size.
//!
//! Additive, benchmark-only code - does NOT touch `src/asr/{mod,decode,mel}.rs`.
//! Structurally a chunked sibling of `decode_nemotron.rs` (from
//! `bench/nemotron-candidate`, issue #18) - same session layout, same greedy
//! RNNT algorithm, restructured to thread decoder state across multiple
//! windowed encoder calls instead of running once over the whole clip.

use anyhow::{Context, Result};
use ort::session::builder::GraphOptimizationLevel;
use ort::session::{Session, SessionInputValue, SessionOutputs};
use ort::value::Tensor;
use serde_json::Value as Json;
use std::borrow::Cow;
use std::path::Path;
use std::sync::Mutex;
use std::time::Instant;

#[path = "mel_nemotron.rs"]
pub mod mel_nemotron;
#[path = "vocab.rs"]
mod vocab;
use vocab::Vocab;

const ENCODER_FILE: &str = "encoder_whole_utterance.onnx";
const DECODER_FILE: &str = "decoder.onnx";
const JOINER_FILE: &str = "joiner.onnx";
const VOCAB_FILE: &str = "vocab.txt";
const CONFIG_FILE: &str = "nemotron_onnx_config.json";

/// From this model's own exported config (`left_context`) - 56 frames = 4.48s.
pub const LEFT_CONTEXT_FRAMES: usize = 56;
/// 7 frames = 560ms, matching the base model's documented `[56,6]` preset.
pub const CHUNK_FRAMES: usize = 7;
/// NeMo FastConformer's standard dw_striding factor (10ms mel hop x 8 =
/// 80ms/encoder-frame) - confirmed consistent with this model's own
/// `left_context=56` frames exactly matching the researched "4.48s" figure
/// (56 x 80ms = 4480ms), not just assumed. See `decode_115m_chunked.rs`'s
/// module docs for why an estimation error here only shifts window sizes,
/// not correctness (frame accounting self-corrects against the model's own
/// reported `encoded_len` each step).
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
        .with_context(|| format!("Nemotron ASR model output missing expected tensor {name:?}"))?
        .try_extract_tensor::<T>()
        .map_err(ort_err)
        .with_context(|| format!("reading Nemotron ASR model output {name:?}"))
}

pub struct ChunkedNemotronAsr {
    encoder: Mutex<Session>,
    decoder: Mutex<Session>,
    joiner: Mutex<Session>,
    vocab: Vocab,
    blank_token_id: i64,
    decoder_hidden_size: usize,
    num_decoder_layers: usize,
    max_symbols_per_step: usize,
    prompt_id: i64,
    cache_shapes: Vec<(String, Vec<usize>)>,
}

struct DecodeState {
    h: Vec<f32>,
    c: Vec<f32>,
    last_token: i64,
    tokens: Vec<i64>,
}

pub struct ChunkedResult {
    pub hypothesis: String,
    pub n_chunks: usize,
    pub chunk_ms: Vec<u128>,
}

impl ChunkedNemotronAsr {
    pub fn new(model_dir: &Path) -> Result<Self> {
        let config_text = std::fs::read_to_string(model_dir.join(CONFIG_FILE))
            .with_context(|| format!("reading {}", model_dir.join(CONFIG_FILE).display()))?;
        let config: Json = serde_json::from_str(&config_text).context("parsing nemotron_onnx_config.json")?;

        let cache_shapes_obj = config["cache_shapes"].as_object().context("missing cache_shapes")?;
        let cache_order = config["cache_input_order"].as_array().context("missing cache_input_order")?;
        let mut cache_shapes = Vec::with_capacity(cache_order.len());
        for name_v in cache_order {
            let name = name_v.as_str().context("cache_input_order entry not a string")?.to_string();
            let shape_v = cache_shapes_obj.get(&name).with_context(|| format!("cache_shapes missing {name:?}"))?;
            let shape: Vec<usize> = shape_v
                .as_array()
                .with_context(|| format!("cache shape for {name:?} not an array"))?
                .iter()
                .map(|x| x.as_u64().map(|v| v as usize).context("cache shape dim not a number"))
                .collect::<Result<_>>()?;
            cache_shapes.push((name, shape));
        }

        let vocab = Vocab::load(&model_dir.join(VOCAB_FILE))?;
        let encoder = load_session(&model_dir.join(ENCODER_FILE))?;
        let decoder = load_session(&model_dir.join(DECODER_FILE))?;
        let joiner = load_session(&model_dir.join(JOINER_FILE))?;

        Ok(Self {
            encoder: Mutex::new(encoder),
            decoder: Mutex::new(decoder),
            joiner: Mutex::new(joiner),
            vocab,
            blank_token_id: config["blank_token_id"].as_i64().context("missing blank_token_id")?,
            decoder_hidden_size: config["decoder_hidden_size"].as_u64().context("missing decoder_hidden_size")? as usize,
            num_decoder_layers: config["num_decoder_layers"].as_u64().context("missing num_decoder_layers")? as usize,
            max_symbols_per_step: config["max_symbols_per_step"].as_u64().context("missing max_symbols_per_step")? as usize,
            prompt_id: config["prompt_id_th_th"].as_i64().context("missing prompt_id_th_th")?,
            cache_shapes,
        })
    }

    pub fn transcribe_chunked(&self, samples: &[f32]) -> Result<ChunkedResult> {
        let total_samples = samples.len();
        let chunk_samples = CHUNK_FRAMES * SUBSAMPLE_FACTOR * mel_nemotron::HOP_LENGTH;

        let mut state = DecodeState {
            h: vec![0f32; self.num_decoder_layers * self.decoder_hidden_size],
            c: vec![0f32; self.num_decoder_layers * self.decoder_hidden_size],
            last_token: self.blank_token_id,
            tokens: Vec::new(),
        };
        let mut cursor = 0usize;
        // See decode_115m_chunked.rs's module docs for why this is a plain
        // running count against a growing-prefix window (never a sliding
        // window start) - an estimate derived from sample math instead
        // caused catastrophic duplicate-decode output.
        let mut frames_done = 0usize;
        let mut chunk_ms = Vec::new();

        if total_samples == 0 {
            return Ok(ChunkedResult { hypothesis: String::new(), n_chunks: 0, chunk_ms });
        }

        while cursor < total_samples {
            let chunk_end = (cursor + chunk_samples).min(total_samples);
            let window = &samples[0..chunk_end];

            let t0 = Instant::now();
            let (features, n_frames) = mel_nemotron::extract(window);
            let (enc_out, encoded_len) = self.run_encoder(&features, n_frames)?;

            if encoded_len > 0 {
                let carried = frames_done.min(encoded_len);
                let new_frame_count = encoded_len - carried;
                if new_frame_count > 0 {
                    let hidden = self.decoder_hidden_size;
                    let new_slice = &enc_out[carried * hidden..encoded_len * hidden];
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
        let mut inputs: Vec<(Cow<'static, str>, SessionInputValue<'static>)> = Vec::new();

        let input_features = Tensor::from_array(([1usize, n_frames, mel_nemotron::N_MELS], features.to_vec()))
            .context("building input_features tensor")?;
        inputs.push((Cow::Borrowed("input_features"), input_features.into()));

        let prompt_ids = Tensor::from_array(([1usize], vec![self.prompt_id])).context("building prompt_ids tensor")?;
        inputs.push((Cow::Borrowed("prompt_ids"), prompt_ids.into()));

        for (name, shape) in &self.cache_shapes {
            let n_elems: usize = shape.iter().product();
            let zeros = vec![0f32; n_elems];
            let t = Tensor::from_array((shape.clone(), zeros)).with_context(|| format!("building zero cache tensor {name:?}"))?;
            inputs.push((Cow::Owned(name.clone()), t.into()));
        }

        let mut session = self.encoder.lock().unwrap();
        let outputs = session.run(inputs).map_err(ort_err).context("running Nemotron ASR encoder")?;

        let (out_shape, out_data) = extract_named_tensor::<f32>(&outputs, "encoder_out")?;
        anyhow::ensure!(out_shape.len() == 3, "unexpected encoder output rank {:?}", out_shape);
        let enc_frames = out_shape[1] as usize;
        Ok((out_data.to_vec(), enc_frames))
    }

    fn decode_new_frames(&self, state: &mut DecodeState, enc_out: &[f32], n_frames: usize) -> Result<()> {
        let hidden = self.decoder_hidden_size;
        for t in 0..n_frames {
            let enc_frame = &enc_out[t * hidden..(t + 1) * hidden];
            let mut symbols_added = 0;
            loop {
                if symbols_added >= self.max_symbols_per_step {
                    break;
                }
                let (dec_out, new_h, new_c) = self.decoder_step(state.last_token, &state.h, &state.c)?;
                let logits = self.joiner_step(enc_frame, &dec_out)?;
                let (k, _v) = argmax(&logits);
                if k as i64 == self.blank_token_id {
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

    fn decoder_step(&self, token: i64, h: &[f32], c: &[f32]) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        let layers = self.num_decoder_layers;
        let hidden = self.decoder_hidden_size;
        let token_t = Tensor::from_array(([1usize, 1usize], vec![token])).context("building token tensor")?;
        let h_t = Tensor::from_array(([layers, 1usize, hidden], h.to_vec())).context("building h_in tensor")?;
        let c_t = Tensor::from_array(([layers, 1usize, hidden], c.to_vec())).context("building c_in tensor")?;

        let mut session = self.decoder.lock().unwrap();
        let outputs = session
            .run(ort::inputs!["token" => token_t, "h_in" => h_t, "c_in" => c_t])
            .map_err(ort_err)
            .context("running Nemotron ASR decoder")?;

        let (_shape, dec_out) = extract_named_tensor::<f32>(&outputs, "decoder_out")?;
        let (_h_shape, h_out) = extract_named_tensor::<f32>(&outputs, "h_out")?;
        let (_c_shape, c_out) = extract_named_tensor::<f32>(&outputs, "c_out")?;
        Ok((dec_out.to_vec(), h_out.to_vec(), c_out.to_vec()))
    }

    fn joiner_step(&self, enc_frame: &[f32], dec_out: &[f32]) -> Result<Vec<f32>> {
        let hidden = self.decoder_hidden_size;
        let enc_t = Tensor::from_array(([1usize, hidden], enc_frame.to_vec())).context("building encoder_frame tensor")?;
        let dec_t = Tensor::from_array(([1usize, hidden], dec_out.to_vec())).context("building decoder_out tensor")?;

        let mut session = self.joiner.lock().unwrap();
        let outputs = session
            .run(ort::inputs!["encoder_frame" => enc_t, "decoder_out" => dec_t])
            .map_err(ort_err)
            .context("running Nemotron ASR joiner")?;

        let (_shape, logits) = extract_named_tensor::<f32>(&outputs, "logits")?;
        Ok(logits.to_vec())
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
        .with_context(|| format!("loading Nemotron ASR model {}", path.display()))
}
