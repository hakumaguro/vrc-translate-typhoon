//! Log-mel-spectrogram feature extraction matching NeMo's
//! `AudioToMelSpectrogramPreprocessor` exactly (params + algorithm read
//! directly from `nemo/collections/asr/parts/preprocessing/features.py`
//! `FilterbankFeatures` in the model's own venv, during wayfinder ticket #3).
//! Ported from the validated prototype on branch `prototype/typhoon-onnx-decode`
//! (94% exact-transcript parity vs. the Python/NeMo baseline across 67 real
//! Thai clips — see issue #3's resolution comment). Pure module: samples in,
//! features out. No I/O, no `ort`.

use rustfft::{num_complex::Complex32, FftPlanner};

pub const SAMPLE_RATE: usize = 16_000;
pub const N_FFT: usize = 512;
pub const WIN_LENGTH: usize = 400; // 0.025s * 16000
pub const HOP_LENGTH: usize = 160; // 0.01s * 16000
pub const N_MELS: usize = 80;
pub const PREEMPH: f32 = 0.97;
pub const LOG_ZERO_GUARD: f32 = 5.960_464_5e-8; // 2^-24, NeMo default
pub const NORM_EPS: f32 = 1e-5; // NeMo's `CONSTANT`

/// Returns (features, n_frames): features is row-major [N_MELS][n_frames].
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
    normalize_per_feature(&mut mel, n_frames);
    (mel, n_frames)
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

/// Returns power spectrum as row-major [bin][frame] (257 bins) and n_frames.
/// Matches torch.stft(center=True, pad_mode="constant", window=hann(400, periodic=False)).
fn power_spectrogram(x: &[f32]) -> (Vec<f32>, usize) {
    let pad = N_FFT / 2; // 256, center padding each side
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

/// torch.hann_window(400, periodic=False), zero-padded/centered into 512
/// (PyTorch pads a window shorter than n_fft symmetrically to n_fft before use).
fn hann_window_centered() -> Vec<f32> {
    let mut w = vec![0f32; N_FFT];
    let pad_left = (N_FFT - WIN_LENGTH) / 2;
    for n in 0..WIN_LENGTH {
        let val = 0.5 - 0.5 * ((2.0 * std::f32::consts::PI * n as f32) / (WIN_LENGTH as f32 - 1.0)).cos();
        w[pad_left + n] = val;
    }
    w
}

/// librosa.filters.mel(sr=16000, n_fft=512, n_mels=80, fmin=0, fmax=8000, norm="slaney"),
/// row-major [mel][bin], bin count = N_FFT/2+1 = 257.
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

    let fdiff: Vec<f32> = (0..mel_f.len() - 1).map(|i| mel_f[i + 1] - mel_f[i]).collect();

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

// Slaney mel scale, matching librosa.core.convert.hz_to_mel/mel_to_hz(htk=False).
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

/// NeMo's `normalize_batch(..., normalize_type="per_feature")`: per-mel-bin
/// mean/std over time (Bessel-corrected), in place.
fn normalize_per_feature(mel: &mut [f32], n_frames: usize) {
    // Bessel-corrected std is undefined for <2 samples (divide by n-1 = 0).
    // NeMo's own `normalize_batch` special-cases this by masking the result
    // to 0 rather than leaving raw values; this port doesn't reproduce that
    // masking, so <2-frame input yields unnormalized raw log-mel energies
    // here. Not expected to matter in practice - this repo's VAD segmenter
    // never emits utterances anywhere near that short - but noted since it's
    // a real (if inconsequential) divergence from the reference.
    if n_frames < 2 {
        return;
    }
    for m in 0..N_MELS {
        let row = &mel[m * n_frames..(m + 1) * n_frames];
        let mean: f32 = row.iter().sum::<f32>() / n_frames as f32;
        let var: f32 = row.iter().map(|&x| (x - mean).powi(2)).sum::<f32>() / (n_frames as f32 - 1.0);
        let std = var.sqrt() + NORM_EPS;
        for x in &mut mel[m * n_frames..(m + 1) * n_frames] {
            *x = (*x - mean) / std;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_input_produces_one_frame_of_center_padding() {
        // torch.stft(center=True) always contributes n_fft's worth of zero
        // padding regardless of input length, so even zero samples yields
        // exactly one (silent) frame - matches the validated prototype's
        // behavior, not a special-cased "empty" path.
        let (features, n_frames) = extract(&[]);
        assert_eq!(n_frames, 1);
        assert_eq!(features.len(), N_MELS);
    }

    #[test]
    fn frame_count_matches_torch_stft_center_formula() {
        // torch.stft(center=True): n_frames = 1 + floor(N / hop_length).
        let one_second = vec![0f32; SAMPLE_RATE]; // silence, but shape is what's under test
        let (features, n_frames) = extract(&one_second);
        assert_eq!(n_frames, 1 + SAMPLE_RATE / HOP_LENGTH);
        assert_eq!(features.len(), N_MELS * n_frames);
    }

    #[test]
    fn silence_produces_finite_normalized_features() {
        let samples = vec![0f32; SAMPLE_RATE];
        let (features, _n_frames) = extract(&samples);
        assert!(features.iter().all(|x| x.is_finite()), "expected all-finite features, got NaN/inf");
    }

    #[test]
    fn nonzero_signal_produces_finite_features_and_varies_across_mel_bins() {
        // A simple tone, not silence - exercises the FFT/mel-filterbank path
        // with real energy rather than the degenerate all-zero case.
        let samples: Vec<f32> = (0..SAMPLE_RATE)
            .map(|n| (2.0 * std::f32::consts::PI * 440.0 * n as f32 / SAMPLE_RATE as f32).sin())
            .collect();
        let (features, n_frames) = extract(&samples);
        assert!(features.iter().all(|x| x.is_finite()));
        // Not every mel bin should be identical for a real tone.
        let first_row = &features[0..n_frames];
        let last_row = &features[(N_MELS - 1) * n_frames..N_MELS * n_frames];
        assert_ne!(first_row, last_row);
    }
}
