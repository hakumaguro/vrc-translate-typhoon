//! Nemotron 0.6B candidate (issue #18, child of #12): in-process ASR driven
//! by the ONNX graphs `service/export_onnx_nemotron.py` produces. Additive,
//! benchmark-only code - does NOT touch `src/asr/decode.rs` or
//! `src/asr/mod.rs` (the validated production Typhoon path). Pulled in by
//! `examples/asr_bench_nemotron.rs` via `#[path]`, mirroring how the existing
//! benchmark examples pull in `src/asr/mod.rs`.
//!
//! Architecture differs substantially from the production model (see
//! `docs/research/nemotron-onnx-export.md` and
//! `docs/research/nemotron-checkpoint-conversion-spike.md`, both on their own
//! branches, plus `service/export_onnx_nemotron.py`'s docstring for what was
//! actually verified against the real converted checkpoint):
//!
//!   - 3 ONNX graphs instead of 2: separate encoder / decoder / joiner, not
//!     one combined decoder_joint graph. The greedy decode loop below calls
//!     the decoder and joiner once per (frame, symbol-in-frame) step, rather
//!     than recomputing joint logits for every encoder frame on every step
//!     the way `src/asr/mod.rs::run_decode` does for the production model's
//!     combined graph.
//!   - 128 mel bins instead of 80 (`mel_nemotron.rs`).
//!   - A doubled, 2-layer LSTM decoder state (`[2, 1, 640]` vs. `[1, 1, 640]`).
//!   - A new `BLANK_INDEX` (15135, i.e. `vocab_size - 1` for this checkpoint's
//!     15,136-entry vocab, vs. 2048 for production) - not a fixed module
//!     constant here since it's read from the export's own metadata JSON.
//!   - A required `prompt_ids` encoder input (language conditioning), fixed
//!     to `th-TH` = 32 for this Thai-only benchmark.
//!
//! The exported encoder graph is deliberately NOT genuine streaming/chunked
//! inference: it runs the *entire* utterance as one "first chunk" with
//! zero left-context caches, which collapses the model's local
//! sliding-window attention (`sliding_window` config) to full non-causal
//! self-attention across the whole clip. This matches issue #16's
//! whole-utterance benchmark methodology exactly (same caveat about testing
//! a streaming-tuned model outside its intended regime) - see
//! `prototype-asr-onnx/bench_nemotron.md` for the actual results.

use anyhow::{Context, Result};
use ort::session::builder::GraphOptimizationLevel;
use ort::session::{Session, SessionInputValue, SessionOutputs};
use ort::value::Tensor;
use serde_json::Value as Json;
use std::borrow::Cow;
use std::path::Path;
use std::sync::Mutex;

#[path = "mel_nemotron.rs"]
pub mod mel_nemotron;
#[path = "vocab.rs"]
mod vocab;
use vocab::Vocab;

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

const ENCODER_FILE: &str = "encoder_whole_utterance.onnx";
const DECODER_FILE: &str = "decoder.onnx";
const JOINER_FILE: &str = "joiner.onnx";
const VOCAB_FILE: &str = "vocab.txt";
const CONFIG_FILE: &str = "nemotron_onnx_config.json";

pub struct NemotronAsr {
    encoder: Mutex<Session>,
    decoder: Mutex<Session>,
    joiner: Mutex<Session>,
    vocab: Vocab,
    blank_token_id: i64,
    decoder_hidden_size: usize,
    num_decoder_layers: usize,
    max_symbols_per_step: usize,
    prompt_id: i64,
    /// (input name, tensor shape), in the exact order the encoder graph
    /// expects its cache inputs - read from the export's own metadata so
    /// this harness never hand-guesses the ~75 cache tensor shapes.
    cache_shapes: Vec<(String, Vec<usize>)>,
}

impl NemotronAsr {
    /// Loads the encoder/decoder/joiner ONNX sessions, vocab, and cache-shape
    /// metadata from `model_dir` (expected to be
    /// `service/typhoon_export_nemotron/`, produced by
    /// `service/export_onnx_nemotron.py` - not committed, see .gitignore).
    pub fn new(model_dir: &Path) -> Result<Self> {
        let config_text = std::fs::read_to_string(model_dir.join(CONFIG_FILE))
            .with_context(|| format!("reading {}", model_dir.join(CONFIG_FILE).display()))?;
        let config: Json =
            serde_json::from_str(&config_text).context("parsing nemotron_onnx_config.json")?;

        let cache_shapes_obj = config["cache_shapes"]
            .as_object()
            .context("nemotron_onnx_config.json missing `cache_shapes`")?;
        let cache_order = config["cache_input_order"]
            .as_array()
            .context("nemotron_onnx_config.json missing `cache_input_order`")?;

        let mut cache_shapes = Vec::with_capacity(cache_order.len());
        for name_v in cache_order {
            let name = name_v
                .as_str()
                .context("cache_input_order entry is not a string")?
                .to_string();
            let shape_v = cache_shapes_obj
                .get(&name)
                .with_context(|| format!("cache_shapes missing entry for {name:?}"))?;
            let shape: Vec<usize> = shape_v
                .as_array()
                .with_context(|| format!("cache shape for {name:?} is not an array"))?
                .iter()
                .map(|x| {
                    x.as_u64()
                        .with_context(|| format!("cache shape dim for {name:?} is not a number"))
                        .map(|v| v as usize)
                })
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
            blank_token_id: config["blank_token_id"]
                .as_i64()
                .context("missing blank_token_id")?,
            decoder_hidden_size: config["decoder_hidden_size"]
                .as_u64()
                .context("missing decoder_hidden_size")? as usize,
            num_decoder_layers: config["num_decoder_layers"]
                .as_u64()
                .context("missing num_decoder_layers")? as usize,
            max_symbols_per_step: config["max_symbols_per_step"]
                .as_u64()
                .context("missing max_symbols_per_step")?
                as usize,
            prompt_id: config["prompt_id_th_th"]
                .as_i64()
                .context("missing prompt_id_th_th")?,
            cache_shapes,
        })
    }

    /// Transcribe 16 kHz mono f32 samples to Thai text, whole-utterance
    /// one-shot (see module docs for the non-causal-mode caveat).
    pub fn transcribe(&self, samples: &[f32]) -> Result<String> {
        let (features, n_frames) = mel_nemotron::extract(samples);
        let (enc_out, enc_frames) = self.run_encoder(&features, n_frames)?;
        if enc_frames == 0 {
            return Ok(String::new());
        }
        let tokens = self.run_decode(&enc_out, enc_frames)?;
        Ok(self.vocab.detokenize(&tokens))
    }

    /// `features` is row-major [n_frames][N_MELS] (mel_nemotron::extract's
    /// layout, matching the ONNX `input_features` shape `(1, T, 128)`
    /// directly - no transpose needed here, unlike the production model).
    fn run_encoder(&self, features: &[f32], n_frames: usize) -> Result<(Vec<f32>, usize)> {
        let mut inputs: Vec<(Cow<'static, str>, SessionInputValue<'static>)> = Vec::new();

        let input_features =
            Tensor::from_array(([1usize, n_frames, mel_nemotron::N_MELS], features.to_vec()))
                .context("building input_features tensor")?;
        inputs.push((Cow::Borrowed("input_features"), input_features.into()));

        let prompt_ids = Tensor::from_array(([1usize], vec![self.prompt_id]))
            .context("building prompt_ids tensor")?;
        inputs.push((Cow::Borrowed("prompt_ids"), prompt_ids.into()));

        for (name, shape) in &self.cache_shapes {
            let n_elems: usize = shape.iter().product();
            let zeros = vec![0f32; n_elems];
            let t = Tensor::from_array((shape.clone(), zeros))
                .with_context(|| format!("building zero cache tensor {name:?}"))?;
            inputs.push((Cow::Owned(name.clone()), t.into()));
        }

        let mut session = self.encoder.lock().unwrap();
        let outputs = session
            .run(inputs)
            .map_err(ort_err)
            .context("running Nemotron ASR encoder")?;

        let (out_shape, out_data) = extract_named_tensor::<f32>(&outputs, "encoder_out")?;
        anyhow::ensure!(
            out_shape.len() == 3,
            "unexpected encoder output rank {:?}",
            out_shape
        );
        let enc_frames = out_shape[1] as usize;
        Ok((out_data.to_vec(), enc_frames))
    }

    /// `enc_out` is row-major [1, enc_frames, decoder_hidden_size].
    fn run_decode(&self, enc_out: &[f32], enc_frames: usize) -> Result<Vec<i64>> {
        let hidden = self.decoder_hidden_size;
        let layers = self.num_decoder_layers;

        let decoder_step =
            |token: i64, h: &[f32], c: &[f32]| -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
                let token_t = Tensor::from_array(([1usize, 1usize], vec![token]))
                    .context("building token tensor")?;
                let h_t = Tensor::from_array(([layers, 1usize, hidden], h.to_vec()))
                    .context("building h_in tensor")?;
                let c_t = Tensor::from_array(([layers, 1usize, hidden], c.to_vec()))
                    .context("building c_in tensor")?;

                let mut session = self.decoder.lock().unwrap();
                let outputs = session
                    .run(ort::inputs!["token" => token_t, "h_in" => h_t, "c_in" => c_t])
                    .map_err(ort_err)
                    .context("running Nemotron ASR decoder")?;

                let (_shape, dec_out) = extract_named_tensor::<f32>(&outputs, "decoder_out")?;
                let (_h_shape, h_out) = extract_named_tensor::<f32>(&outputs, "h_out")?;
                let (_c_shape, c_out) = extract_named_tensor::<f32>(&outputs, "c_out")?;
                Ok((dec_out.to_vec(), h_out.to_vec(), c_out.to_vec()))
            };

        let joiner_step = |enc_frame: &[f32], dec_out: &[f32]| -> Result<Vec<f32>> {
            let enc_t = Tensor::from_array(([1usize, hidden], enc_frame.to_vec()))
                .context("building encoder_frame tensor")?;
            let dec_t = Tensor::from_array(([1usize, hidden], dec_out.to_vec()))
                .context("building decoder_out tensor")?;

            let mut session = self.joiner.lock().unwrap();
            let outputs = session
                .run(ort::inputs!["encoder_frame" => enc_t, "decoder_out" => dec_t])
                .map_err(ort_err)
                .context("running Nemotron ASR joiner")?;

            let (_shape, logits) = extract_named_tensor::<f32>(&outputs, "logits")?;
            Ok(logits.to_vec())
        };

        greedy_decode(
            enc_out,
            enc_frames,
            hidden,
            layers,
            self.blank_token_id,
            self.max_symbols_per_step,
            decoder_step,
            joiner_step,
        )
    }
}

/// Greedy RNNT decode loop for a split decoder/joiner graph pair (vs.
/// `src/asr/decode.rs::greedy_decode`'s single combined decoder_joint call
/// that returns logits for every encoder frame at once). Per NeMo's
/// `GreedyRNNTInfer._greedy_decode` algorithm (blank/SOS-initialized decoder
/// state, up to `max_symbols_per_step` emissions per encoder frame, decoder
/// state only advances on a non-blank prediction) - same algorithm
/// `decode.rs` already implements, just restructured for two separate ONNX
/// calls per step instead of one, and with `blank_token_id`/state
/// size/`max_symbols_per_step` as parameters instead of fixed constants
/// (this checkpoint's blank index and decoder shape differ from
/// production's).
///
/// `enc_out` is row-major [1, n_frames, hidden]. Pure w.r.t. `ort` - the
/// decoder/joiner calls are injected as closures, mirroring `decode.rs`'s
/// design so this is unit-testable without a real ONNX session.
#[allow(clippy::too_many_arguments)]
pub fn greedy_decode(
    enc_out: &[f32],
    n_frames: usize,
    hidden: usize,
    num_layers: usize,
    blank_token_id: i64,
    max_symbols_per_step: usize,
    mut decoder_step: impl FnMut(i64, &[f32], &[f32]) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)>,
    mut joiner_step: impl FnMut(&[f32], &[f32]) -> Result<Vec<f32>>,
) -> Result<Vec<i64>> {
    let mut h = vec![0f32; num_layers * hidden];
    let mut c = vec![0f32; num_layers * hidden];
    let mut last_token = blank_token_id;
    let mut tokens = Vec::new();

    for t in 0..n_frames {
        let enc_frame = &enc_out[t * hidden..(t + 1) * hidden];
        let mut symbols_added = 0;
        loop {
            if symbols_added >= max_symbols_per_step {
                break;
            }
            let (dec_out, new_h, new_c) = decoder_step(last_token, &h, &c)?;
            let logits = joiner_step(enc_frame, &dec_out)?;
            let (k, _v) = argmax(&logits);

            if k as i64 == blank_token_id {
                break;
            }
            tokens.push(k as i64);
            last_token = k as i64;
            h = new_h;
            c = new_c;
            symbols_added += 1;
        }
    }
    Ok(tokens)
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

#[cfg(test)]
mod tests {
    use super::*;

    const BLANK: i64 = 100;
    const VOCAB_PLUS_BLANK: usize = 101;
    const HIDDEN: usize = 2;
    const LAYERS: usize = 2;

    fn always_blank_logits() -> Vec<f32> {
        let mut logits = vec![0f32; VOCAB_PLUS_BLANK];
        logits[BLANK as usize] = 100.0;
        logits
    }

    #[test]
    fn all_blank_produces_no_tokens() {
        let n_frames = 3;
        let enc_out = vec![0f32; n_frames * HIDDEN];
        let decoder_step = |_last: i64, _h: &[f32], _c: &[f32]| {
            Ok((
                vec![0f32; HIDDEN],
                vec![0f32; LAYERS * HIDDEN],
                vec![0f32; LAYERS * HIDDEN],
            ))
        };
        let joiner_step = |_enc: &[f32], _dec: &[f32]| Ok(always_blank_logits());
        let tokens = greedy_decode(
            &enc_out,
            n_frames,
            HIDDEN,
            LAYERS,
            BLANK,
            10,
            decoder_step,
            joiner_step,
        )
        .unwrap();
        assert!(tokens.is_empty());
    }

    #[test]
    fn decoder_state_persists_across_frames_not_reset_per_frame() {
        // call 1 -> token, call 2 -> blank (ends frame 0), call 3 -> token, call 4 -> blank.
        let n_frames = 2;
        let enc_out = vec![0f32; n_frames * HIDDEN];
        let call = std::cell::Cell::new(0usize);
        let decoder_step = |_last: i64, _h: &[f32], _c: &[f32]| {
            Ok((
                vec![0f32; HIDDEN],
                vec![1f32; LAYERS * HIDDEN],
                vec![1f32; LAYERS * HIDDEN],
            ))
        };
        let joiner_step = |_enc: &[f32], _dec: &[f32]| {
            let n = call.get();
            call.set(n + 1);
            let mut logits = vec![0f32; VOCAB_PLUS_BLANK];
            let idx = if n % 2 == 0 { 2 } else { BLANK as usize };
            logits[idx] = 100.0;
            Ok(logits)
        };
        let tokens = greedy_decode(
            &enc_out,
            n_frames,
            HIDDEN,
            LAYERS,
            BLANK,
            10,
            decoder_step,
            joiner_step,
        )
        .unwrap();
        assert_eq!(tokens, vec![2, 2]);
    }

    #[test]
    fn never_blank_caps_at_max_symbols_per_step() {
        let n_frames = 1;
        let enc_out = vec![0f32; n_frames * HIDDEN];
        let decoder_step = |_last: i64, _h: &[f32], _c: &[f32]| {
            Ok((
                vec![0f32; HIDDEN],
                vec![0f32; LAYERS * HIDDEN],
                vec![0f32; LAYERS * HIDDEN],
            ))
        };
        let joiner_step = |_enc: &[f32], _dec: &[f32]| {
            let mut logits = vec![0f32; VOCAB_PLUS_BLANK];
            logits[0] = 100.0; // never blank
            Ok(logits)
        };
        let tokens = greedy_decode(
            &enc_out,
            n_frames,
            HIDDEN,
            LAYERS,
            BLANK,
            10,
            decoder_step,
            joiner_step,
        )
        .unwrap();
        assert_eq!(tokens.len(), 10);
        assert!(tokens.iter().all(|&t| t == 0));
    }

    #[test]
    fn zero_frames_produces_no_tokens_and_no_calls() {
        let enc_out: Vec<f32> = Vec::new();
        let decoder_step =
            |_last: i64, _h: &[f32], _c: &[f32]| -> Result<_> { panic!("should not be called") };
        let joiner_step =
            |_enc: &[f32], _dec: &[f32]| -> Result<_> { panic!("should not be called") };
        let tokens = greedy_decode(
            &enc_out,
            0,
            HIDDEN,
            LAYERS,
            BLANK,
            10,
            decoder_step,
            joiner_step,
        )
        .unwrap();
        assert!(tokens.is_empty());
    }
}
