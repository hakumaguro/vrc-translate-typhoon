//! In-process Thai ASR: replaces the HTTP-based Typhoon Python service
//! (`src/typhoon.rs`) with a pure-Rust pipeline running the same
//! `typhoon-asr-realtime` model, exported to ONNX and driven by a
//! hand-written transducer decode loop (`ort` crate). Ported from the
//! validated prototype on branch `prototype/typhoon-onnx-decode` — 94%
//! exact-transcript parity vs. the Python/NeMo baseline across 67 real Thai
//! clips (see issue #3's resolution comment for full methodology).
//!
//! `TyphoonAsr` is a drop-in replacement for `typhoon::Typhoon`: same
//! `new()` / `transcribe(&self, samples: &[f32]) -> Result<String>` seam,
//! called from `worker.rs` in exactly the same place.

mod decode;
mod mel;
mod vocab;

use anyhow::{Context, Result};
use ort::session::builder::GraphOptimizationLevel;
use ort::session::{Session, SessionOutputs};
use ort::value::Tensor;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use vocab::Vocab;

/// `SessionOutputs`'s `Index<&str>` impl panics on an unknown key; this
/// extracts a named tensor with a proper `Result` instead, so a mismatched
/// output name (a stale/corrupted `.onnx` file, a re-export with different
/// names) surfaces as an actionable error rather than poisoning the `Mutex`
/// the caller is holding the session lock through.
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

const ENCODER_FILE: &str = "encoder-typhoon-asr-realtime.onnx";
const DECODER_JOINT_FILE: &str = "decoder_joint-typhoon-asr-realtime.onnx";
const VOCAB_FILE: &str = "vocab.txt";
const MODEL_SUBDIR: &str = "service/typhoon_export";

const ENCODER_DIM: usize = 512;
const HIDDEN_DIM: usize = 640;
const VOCAB_PLUS_BLANK: usize = 2049;

pub struct TyphoonAsr {
    encoder: Mutex<Session>,
    decoder_joint: Mutex<Session>,
    vocab: Vocab,
}

// ort's SessionBuilder errors hold raw pointers (not Send+Sync), so they
// can't flow through `?` into anyhow directly - stringify first.
fn ort_err<E: std::fmt::Display>(e: E) -> anyhow::Error {
    anyhow::anyhow!("{e}")
}

impl TyphoonAsr {
    /// Loads the encoder + decoder/joint ONNX sessions and the vocab. Fails
    /// fast with an actionable error (not a panic) if the model files can't
    /// be found or loaded - no Python process is started and no HTTP call is
    /// made.
    pub fn new() -> Result<TyphoonAsr> {
        let dir = locate_model_dir().context(
            "Typhoon ASR model files not found (looked for a `service/typhoon_export/` \
             directory next to the executable and in a few parent directories). \
             Regenerate them with `service/export_onnx.py` (see CLAUDE.md).",
        )?;

        let vocab = Vocab::load(&dir.join(VOCAB_FILE))?;

        let encoder = load_session(&dir.join(ENCODER_FILE))?;
        let decoder_joint = load_session(&dir.join(DECODER_JOINT_FILE))?;

        Ok(TyphoonAsr {
            encoder: Mutex::new(encoder),
            decoder_joint: Mutex::new(decoder_joint),
            vocab,
        })
    }

    /// Transcribe 16 kHz mono f32 samples to Thai text. Sequential-only,
    /// matching how `worker.rs` already calls this (one utterance at a time,
    /// no concurrent calls) - the `Mutex`es below are just to satisfy `&self`
    /// against `ort::Session::run`'s `&mut self`, not a concurrency feature.
    pub fn transcribe(&self, samples: &[f32]) -> Result<String> {
        // `mel::extract` always yields >= 1 frame (torch.stft's center
        // padding contributes at least one, even for empty input - see its
        // tests), so there's no `n_frames == 0` case to special-case here;
        // the encoder's own downsampling is what can legitimately collapse a
        // short clip to zero frames, handled below.
        let (features, n_frames) = mel::extract(samples);
        let (encoder_outputs, encoded_len) = self.run_encoder(&features, n_frames)?;
        if encoded_len == 0 {
            return Ok(String::new());
        }

        let tokens = self.run_decode(&encoder_outputs, encoded_len)?;
        Ok(self.vocab.detokenize(&tokens))
    }

    fn run_encoder(&self, features: &[f32], n_frames: usize) -> Result<(Vec<f32>, usize)> {
        let audio_signal = Tensor::from_array(([1usize, mel::N_MELS, n_frames], features.to_vec()))
            .context("building audio_signal tensor")?;
        let length = Tensor::from_array(([1usize], vec![n_frames as i64]))
            .context("building length tensor")?;

        let mut session = self.encoder.lock().unwrap();
        let outputs = session
            .run(ort::inputs![
                "audio_signal" => audio_signal,
                "length" => length,
            ])
            .map_err(ort_err)
            .context("running ASR encoder")?;

        let (out_shape, out_data) = extract_named_tensor::<f32>(&outputs, "outputs")?;
        let (_len_shape, len_data) = extract_named_tensor::<i64>(&outputs, "encoded_lengths")?;

        anyhow::ensure!(out_shape.len() == 3, "unexpected encoder output rank {:?}", out_shape);
        let encoded_len = *len_data.first().context("encoder encoded_lengths output was empty")?;
        Ok((out_data.to_vec(), encoded_len as usize))
    }

    /// `encoder_outputs` is row-major [1, ENCODER_DIM, T] (T = encoded_len).
    /// Runs the greedy decode loop, calling decoder_joint once per
    /// (frame, symbol-in-frame) decode step.
    fn run_decode(&self, encoder_outputs: &[f32], encoded_len: usize) -> Result<Vec<i64>> {
        let joint_step = |last_token: i64, h: &[f32], c: &[f32]| -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
            let encoder_outputs_t =
                Tensor::from_array(([1usize, ENCODER_DIM, encoded_len], encoder_outputs.to_vec()))
                    .context("building encoder_outputs tensor")?;
            let targets = Tensor::from_array(([1usize, 1usize], vec![last_token as i32]))
                .context("building targets tensor")?;
            let target_length =
                Tensor::from_array(([1usize], vec![1i32])).context("building target_length tensor")?;
            let input_states_1 = Tensor::from_array(([1usize, 1usize, HIDDEN_DIM], h.to_vec()))
                .context("building input_states_1 tensor")?;
            let input_states_2 = Tensor::from_array(([1usize, 1usize, HIDDEN_DIM], c.to_vec()))
                .context("building input_states_2 tensor")?;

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
        };

        decode::greedy_decode(encoded_len, VOCAB_PLUS_BLANK, HIDDEN_DIM, Box::new(joint_step))
    }
}

fn load_session(path: &Path) -> Result<Session> {
    Session::builder()
        .map_err(ort_err)?
        .with_optimization_level(GraphOptimizationLevel::Level1)
        .map_err(ort_err)?
        .commit_from_file(path)
        .with_context(|| format!("loading ASR model {}", path.display()))
}

/// Search the working directory and the executable's directory (plus a few
/// parents, to cover `target/debug/app.exe`) for `service/typhoon_export/`
/// containing all three required model files - mirrors `service.rs::locate`'s
/// existing search strategy for the Python service. Deliberately not shared
/// with that function: `src/asr` must always compile (the default build),
/// while `service.rs` is about to move behind the `python-asr-fallback`
/// Cargo feature (ticket #7) - factoring this out now would either couple
/// the default build to the soon-to-be-gated module, or require guessing at
/// #7's eventual shared-helper location today.
fn locate_model_dir() -> Option<PathBuf> {
    let mut roots: Vec<PathBuf> = Vec::new();
    if let Ok(cwd) = std::env::current_dir() {
        roots.push(cwd);
    }
    if let Ok(exe) = std::env::current_exe() {
        let mut p = exe.parent().map(Path::to_path_buf);
        for _ in 0..4 {
            if let Some(dir) = p {
                roots.push(dir.clone());
                p = dir.parent().map(Path::to_path_buf);
            }
        }
    }

    for root in &roots {
        let dir = root.join(MODEL_SUBDIR);
        if dir.join(ENCODER_FILE).exists() && dir.join(DECODER_JOINT_FILE).exists() && dir.join(VOCAB_FILE).exists() {
            return Some(dir);
        }
    }
    None
}
