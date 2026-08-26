//! Log-mel-spectrogram feature extraction for the Nemotron 0.6B candidate
//! (issue #18, child of #12), matching `transformers.models.
//! nemotron_asr_streaming.NemotronAsrStreamingFeatureExtractor` (read
//! directly from the installed `transformers==5.15.1` package during that
//! benchmark, not guessed) rather than `src/asr/mel.rs`'s NeMo
//! `AudioToMelSpectrogramPreprocessor` port. Two real differences from
//! `mel.rs`, both confirmed against that source, not assumed:
//!
//!   1. `N_MELS = 128` instead of 80 - confirmed against the converted
//!      checkpoint's own `encoder_config.num_mel_bins`.
//!   2. **No per-feature mean/std normalization at all.** `mel.rs` applies
//!      NeMo's `normalize_batch(normalize_type="per_feature")` after the log
//!      step; `NemotronAsrStreamingFeatureExtractor.__call__` does not - its
//!      own source comment states outright "NemotronAsrStreaming never
//!      normalizes the mel features". An earlier version of this file
//!      copied `mel.rs`'s normalization step by analogy, which silently
//!      produced near-100% CER garbage (no error, no NaN - just wrong
//!      numbers) until caught by comparing against a real ONNX Runtime run
//!      on the actual test corpus. See `prototype-asr-onnx/bench_nemotron.md`.
//!
//! FFT size, hop/window length, and preemphasis are otherwise unchanged
//! (confirmed identical to `mel.rs`'s constants). Unnormalized features are
//! also exactly what issue #22's chunked/causal harness needs: a window fed
//! to the encoder gets the same per-frame values regardless of how much
//! surrounding context is in that window, since there's no whole-window
//! mean/std step to make windowing itself change the numbers.
//!
//! Deliberately a copy of `mel.rs`, not a parameterized shared module - this
//! is throwaway benchmark code for a candidate model, not production; keeping
//! it additive avoids any risk of touching the validated production path.
//! Copied verbatim from branch `bench/nemotron-candidate` (issue #18) for
//! issue #22's chunked-decode sanity check - not modified.
//! Pure module: samples in, features out. No I/O, no `ort`.

use rustfft::{FftPlanner, num_complex::Complex32};

pub const SAMPLE_RATE: usize = 16_000;
pub const N_FFT: usize = 512;
pub const WIN_LENGTH: usize = 400;
pub const HOP_LENGTH: usize = 160;
pub const N_MELS: usize = 128;
pub const PREEMPH: f32 = 0.97;
pub const LOG_ZERO_GUARD: f32 = 5.960_464_5e-8; // 2^-24

/// Returns (features, n_frames): features is row-major [n_frames][N_MELS]
/// (note: transposed vs. mel.rs's [N_MELS][n_frames] - the Nemotron encoder's
/// `input_features` ONNX input is `(1, T, n_mels)`, not `(1, n_mels, T)`).
pub fn extract(samples: &[f32]) -> (Vec<f32>, usize) {
    let pre = preemphasize(samples);
    let (power, n_frames) = power_spectrogram(&pre);
    let fb = mel_filterbank();
    let mut mel = vec![0f32; N_MELS * n_frames];
    for m in 0..N_MELS {
        for t in 0..n_frames {
            let mut acc = 0f32;
            for k in 0..(N_FFT / 2 + 1) {
                acc += fb[m * (N_FFT / 2 + 1) + k] * power[k * n_frames + t];
            }
            mel[m * n_frames + t] = (acc + LOG_ZERO_GUARD).ln();
        }
    }
    // Unlike the production model's mel.rs, NemotronAsrStreamingFeatureExtractor
    // applies NO per-feature mean/std normalization - confirmed directly from
    // its source (transformers.models.nemotron_asr_streaming.feature_extraction_
    // nemotron_asr_streaming.NemotronAsrStreamingFeatureExtractor.__call__'s own
    // comment: "NemotronAsrStreaming never normalizes the mel features"). An
    // earlier version of this file copied mel.rs's normalization step, which
    // silently broke every prediction (near-100% CER, no error) until caught by
    // comparing against a real ONNX Runtime run - see bench_nemotron.md.

    // Transpose [N_MELS][n_frames] -> [n_frames][N_MELS] for the ONNX input layout.
    let mut out = vec![0f32; N_MELS * n_frames];
    for m in 0..N_MELS {
        for t in 0..n_frames {
            out[t * N_MELS + m] = mel[m * n_frames + t];
        }
    }
    (out, n_frames)
}

fn preemphasize(x: &[f32]) -> Vec<f32> {
    if x.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(x.len());
    out.push(x[0]);
    for i in 1..x.len() {
        out.push(x[i] - PREEMPH * x[i - 1]);
    }
    out
}

fn power_spectrogram(x: &[f32]) -> (Vec<f32>, usize) {
    let pad = N_FFT / 2;
    let mut padded = vec![0f32; pad];
    padded.extend_from_slice(x);
    padded.extend(std::iter::repeat(0f32).take(pad));

    let n_frames = if padded.len() >= N_FFT {
        1 + (padded.len() - N_FFT) / HOP_LENGTH
    } else {
        0
    };

    let window = hann_window_centered();

    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(N_FFT);

    let n_bins = N_FFT / 2 + 1;
    let mut power = vec![0f32; n_bins * n_frames];
    let mut buf = vec![Complex32::new(0.0, 0.0); N_FFT];

    for t in 0..n_frames {
        let start = t * HOP_LENGTH;
        for n in 0..N_FFT {
            buf[n] = Complex32::new(padded[start + n] * window[n], 0.0);
        }
        fft.process(&mut buf);
        for k in 0..n_bins {
            let c = buf[k];
            power[k * n_frames + t] = c.re * c.re + c.im * c.im;
        }
    }
    (power, n_frames)
}

fn hann_window_centered() -> Vec<f32> {
    let mut w = vec![0f32; N_FFT];
    let pad_left = (N_FFT - WIN_LENGTH) / 2;
    for n in 0..WIN_LENGTH {
        let val =
            0.5 - 0.5 * ((2.0 * std::f32::consts::PI * n as f32) / (WIN_LENGTH as f32 - 1.0)).cos();
        w[pad_left + n] = val;
    }
    w
}

/// librosa.filters.mel(sr=16000, n_fft=512, n_mels=128, fmin=0, fmax=8000, norm="slaney").
fn mel_filterbank() -> Vec<f32> {
    let n_bins = N_FFT / 2 + 1;
    let fmin = 0.0f32;
    let fmax = SAMPLE_RATE as f32 / 2.0;

    let fftfreqs: Vec<f32> = (0..n_bins)
        .map(|k| k as f32 * SAMPLE_RATE as f32 / N_FFT as f32)
        .collect();

    let n_pts = N_MELS + 2;
    let mel_min = hz_to_mel(fmin);
    let mel_max = hz_to_mel(fmax);
    let mel_pts_mel: Vec<f32> = (0..n_pts)
        .map(|i| mel_min + (mel_max - mel_min) * i as f32 / (n_pts as f32 - 1.0))
        .collect();
    let mel_f: Vec<f32> = mel_pts_mel.iter().map(|&m| mel_to_hz(m)).collect();

    let fdiff: Vec<f32> = (0..mel_f.len() - 1)
        .map(|i| mel_f[i + 1] - mel_f[i])
        .collect();

    let mut weights = vec![0f32; N_MELS * n_bins];
    for i in 0..N_MELS {
        for (k, &f) in fftfreqs.iter().enumerate() {
            let lower = -(mel_f[i] - f) / fdiff[i];
            let upper = (mel_f[i + 2] - f) / fdiff[i + 1];
            weights[i * n_bins + k] = lower.min(upper).max(0.0);
        }
        let enorm = 2.0 / (mel_f[i + 2] - mel_f[i]);
        for k in 0..n_bins {
            weights[i * n_bins + k] *= enorm;
        }
    }
    weights
}

fn hz_to_mel(f: f32) -> f32 {
    let f_sp = 200.0 / 3.0;
    let min_log_hz = 1000.0f32;
    let min_log_mel = min_log_hz / f_sp;
    let logstep = 6.4f32.ln() / 27.0;
    if f >= min_log_hz {
        min_log_mel + (f / min_log_hz).ln() / logstep
    } else {
        f / f_sp
    }
}

fn mel_to_hz(mel: f32) -> f32 {
    let f_sp = 200.0 / 3.0;
    let min_log_hz = 1000.0f32;
    let min_log_mel = min_log_hz / f_sp;
    let logstep = 6.4f32.ln() / 27.0;
    if mel >= min_log_mel {
        min_log_hz * (logstep * (mel - min_log_mel)).exp()
    } else {
        f_sp * mel
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_input_produces_one_frame_of_center_padding() {
        let (features, n_frames) = extract(&[]);
        assert_eq!(n_frames, 1);
        assert_eq!(features.len(), N_MELS);
    }

    #[test]
    fn frame_count_matches_torch_stft_center_formula() {
        let one_second = vec![0f32; SAMPLE_RATE];
        let (features, n_frames) = extract(&one_second);
        assert_eq!(n_frames, 1 + SAMPLE_RATE / HOP_LENGTH);
        assert_eq!(features.len(), N_MELS * n_frames);
    }

    #[test]
    fn silence_produces_finite_normalized_features() {
        let samples = vec![0f32; SAMPLE_RATE];
        let (features, _n_frames) = extract(&samples);
        assert!(features.iter().all(|x| x.is_finite()));
    }

    #[test]
    fn nonzero_signal_produces_finite_features_and_varies_across_mel_bins() {
        let samples: Vec<f32> = (0..SAMPLE_RATE)
            .map(|n| (2.0 * std::f32::consts::PI * 440.0 * n as f32 / SAMPLE_RATE as f32).sin())
            .collect();
        let (features, _n_frames) = extract(&samples);
        assert!(features.iter().all(|x| x.is_finite()));
        // features is [n_frames][N_MELS]; compare mel bin 0 vs bin N_MELS-1 at frame 0.
        assert_ne!(features[0], features[N_MELS - 1]);
    }
}
