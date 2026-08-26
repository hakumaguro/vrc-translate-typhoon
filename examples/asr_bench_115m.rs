// Wayfinder ticket #17 (child of #12): benchmarks Candidate A
// (typhoon-ai/typhoon-asr-streaming-115m) against the same 67-clip corpus
// and methodology as issue #11 / #16 (examples/asr_bench.rs), run in two
// modes selected by a CLI flag:
//
//   cargo run --release --example asr_bench_115m               (ASR-only)
//   cargo run --release --example asr_bench_115m -- --ngram     (+ n-gram shallow fusion)
//   cargo run --release --example asr_bench_115m -- --ngram --alpha 0.3
//
// Reads the model from service/typhoon_export_115m/ (own export, see
// service/export_onnx_115m.py - never overwrites the production
// service/typhoon_export/ the app actually loads) and, in --ngram mode, the
// KenLM ARPA n-gram model from service/ngram_115m/ngram_4gram_bpe2048.arpa
// (see src/asr/arpa.rs). Both paths are gitignored, not committed.
//
// This is a standalone copy of src/asr/mod.rs's TyphoonAsr session-loading
// code, parameterized for a different model directory/filenames, and
// switching between src/asr/decode.rs (production greedy decode, unmodified)
// and src/asr/decode_ngram.rs (shallow-fusion variant, benchmark-only) based
// on the --ngram flag. Kept out of src/asr/mod.rs entirely so the production
// TyphoonAsr / decode.rs path is untouched by any of this.
#[path = "../src/asr/decode.rs"]
mod decode;
#[path = "../src/asr/decode_ngram.rs"]
mod decode_ngram;
#[path = "../src/asr/arpa.rs"]
mod arpa;
#[path = "../src/asr/mel.rs"]
mod mel;
#[path = "../src/asr/vocab.rs"]
mod vocab;

use anyhow::{Context, Result};
use arpa::ArpaModel;
use ort::session::builder::GraphOptimizationLevel;
use ort::session::{Session, SessionOutputs};
use ort::value::Tensor;
use std::fs;
use std::path::Path;
use std::sync::Mutex;
use std::time::Instant;
use vocab::Vocab;

const MODEL_DIR: &str = "service/typhoon_export_115m";
const ENCODER_FILE: &str = "encoder-typhoon-asr-streaming-115m.onnx";
const DECODER_JOINT_FILE: &str = "decoder_joint-typhoon-asr-streaming-115m.onnx";
const VOCAB_FILE: &str = "vocab.txt";
const ARPA_PATH: &str = "service/ngram_115m/ngram_4gram_bpe2048.arpa";

// Same architecture as the production typhoon-asr-realtime export (115M is
// a direct finetune of it, per #16/#17) - verified against this export's
// actual ONNX shapes at load time by `ort` erroring loudly on any mismatch.
const ENCODER_DIM: usize = 512;
const HIDDEN_DIM: usize = 640;
const VOCAB_PLUS_BLANK: usize = 2049;

const MANIFEST: &str = "prototype-asr-onnx/testclips/manifest.tsv";
const CLIP_DIR: &str = "prototype-asr-onnx/testclips";

fn ort_err<E: std::fmt::Display>(e: E) -> anyhow::Error {
    anyhow::anyhow!("{e}")
}

fn extract_named_tensor<'a, T: ort::tensor::PrimitiveTensorElementType>(
    outputs: &'a SessionOutputs<'_>,
    name: &str,
) -> Result<(&'a ort::tensor::Shape, &'a [T])> {
    outputs
        .get(name)
        .with_context(|| format!("model output missing expected tensor {name:?}"))?
        .try_extract_tensor::<T>()
        .map_err(ort_err)
        .with_context(|| format!("reading model output {name:?}"))
}

fn load_session(path: &Path) -> Result<Session> {
    Session::builder()
        .map_err(ort_err)?
        .with_optimization_level(GraphOptimizationLevel::Level1)
        .map_err(ort_err)?
        .commit_from_file(path)
        .with_context(|| format!("loading model {}", path.display()))
}

struct Asr115m {
    encoder: Mutex<Session>,
    decoder_joint: Mutex<Session>,
    vocab: Vocab,
    lm: Option<(ArpaModel, f32)>, // (model, alpha)
}

impl Asr115m {
    fn new(with_ngram: bool, alpha: f32) -> Result<Self> {
        let dir = Path::new(MODEL_DIR);
        anyhow::ensure!(
            dir.join(ENCODER_FILE).exists() && dir.join(DECODER_JOINT_FILE).exists() && dir.join(VOCAB_FILE).exists(),
            "115M model files not found under {MODEL_DIR} - run `service/.venv/Scripts/python.exe \
             service/export_onnx_115m.py` from `service/` first (see CLAUDE.md's ONNX export section)."
        );
        let vocab = Vocab::load(&dir.join(VOCAB_FILE))?;
        let encoder = load_session(&dir.join(ENCODER_FILE))?;
        let decoder_joint = load_session(&dir.join(DECODER_JOINT_FILE))?;

        let lm = if with_ngram {
            let path = Path::new(ARPA_PATH);
            anyhow::ensure!(
                path.exists(),
                "ARPA file not found at {ARPA_PATH} - download \
                 typhoon-ai/typhoon-asr-streaming-115m-ngram's ngram_4gram_bpe2048.arpa there first."
            );
            eprintln!("loading ARPA n-gram model from {ARPA_PATH} (~2.7GB, this takes a while)...");
            let t = Instant::now();
            let model = ArpaModel::load(path)?;
            eprintln!("ARPA model loaded in {:.1}s (max order {})", t.elapsed().as_secs_f32(), model.max_order());
            Some((model, alpha))
        } else {
            None
        };

        Ok(Self { encoder: Mutex::new(encoder), decoder_joint: Mutex::new(decoder_joint), vocab, lm })
    }

    fn transcribe(&self, samples: &[f32]) -> Result<String> {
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

    fn run_decode(&self, encoder_outputs: &[f32], encoded_len: usize) -> Result<Vec<i64>> {
        let joint_step = |last_token: i64, h: &[f32], c: &[f32]| -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
            let encoder_outputs_t =
                Tensor::from_array(([1usize, ENCODER_DIM, encoded_len], encoder_outputs.to_vec()))
                    .context("building encoder_outputs tensor")?;
            let targets =
                Tensor::from_array(([1usize, 1usize], vec![last_token as i32])).context("building targets tensor")?;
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

        match &self.lm {
            None => decode::greedy_decode(encoded_len, VOCAB_PLUS_BLANK, HIDDEN_DIM, Box::new(joint_step)),
            Some((lm, alpha)) => decode_ngram::greedy_decode_with_lm(
                encoded_len,
                VOCAB_PLUS_BLANK,
                HIDDEN_DIM,
                *alpha,
                lm,
                Box::new(joint_step),
            ),
        }
    }
}

struct Row {
    id: String,
    wav_filename: String,
    reference: String,
    duration_s: f32,
}

fn parse_manifest(path: &str) -> Vec<Row> {
    let text = fs::read_to_string(path).unwrap_or_else(|e| panic!("reading {path}: {e}"));
    text.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|line| {
            let mut cols = line.split('\t');
            let id = cols.next().expect("manifest: missing id column").to_string();
            let wav_path = cols.next().expect("manifest: missing path column");
            let reference = cols.next().expect("manifest: missing reference column").to_string();
            let duration_s: f32 = cols.next().and_then(|s| s.trim().parse().ok()).unwrap_or(0.0);
            let wav_filename = Path::new(wav_path)
                .file_name()
                .unwrap_or_else(|| panic!("manifest row {id}: bad wav path {wav_path:?}"))
                .to_string_lossy()
                .to_string();
            Row { id, wav_filename, reference, duration_s }
        })
        .collect()
}

/// Minimal canonical-WAV chunk scan, same as examples/asr_bench.rs.
fn read_wav_16k_mono_f32(path: &Path) -> Vec<f32> {
    let bytes = fs::read(path).unwrap_or_else(|e| panic!("reading {}: {e}", path.display()));
    assert_eq!(&bytes[0..4], b"RIFF", "{}: not a RIFF file", path.display());
    assert_eq!(&bytes[8..12], b"WAVE", "{}: not a WAVE file", path.display());

    let mut pos = 12;
    let mut data: Option<&[u8]> = None;
    let (mut sample_rate, mut bits_per_sample, mut channels) = (0u32, 0u16, 0u16);
    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
        let body_start = pos + 8;
        let body_end = (body_start + size).min(bytes.len());
        if id == b"fmt " {
            channels = u16::from_le_bytes(bytes[body_start + 2..body_start + 4].try_into().unwrap());
            sample_rate = u32::from_le_bytes(bytes[body_start + 4..body_start + 8].try_into().unwrap());
            bits_per_sample = u16::from_le_bytes(bytes[body_start + 14..body_start + 16].try_into().unwrap());
        } else if id == b"data" {
            data = Some(&bytes[body_start..body_end]);
        }
        pos = body_start + size + (size % 2);
    }

    let data = data.unwrap_or_else(|| panic!("{}: no data chunk", path.display()));
    assert_eq!(sample_rate, 16_000, "{}: expected 16kHz, got {sample_rate}", path.display());
    assert_eq!(channels, 1, "{}: expected mono, got {channels} channels", path.display());
    assert_eq!(bits_per_sample, 16, "{}: expected 16-bit PCM, got {bits_per_sample}", path.display());

    data.chunks_exact(2).map(|b| i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0).collect()
}

/// Character-level Levenshtein distance (CER numerator).
fn char_edit_distance(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    edit_distance(&a, &b)
}

/// Whitespace-tokenized word-level Levenshtein distance (WER numerator).
/// Caveat (documented in the report too): this corpus's Thai reference
/// transcripts have no whitespace word boundaries (Thai script doesn't
/// space-delimit words), so most rows tokenize to a single "word" and WER
/// on them degenerates toward a sentence-level exact/not-exact signal
/// rather than a true word-error-rate. Reported for completeness per the
/// ticket's ask, not as a substitute for CER on this corpus.
fn word_edit_distance(a: &str, b: &str) -> usize {
    let a: Vec<&str> = a.split_whitespace().collect();
    let b: Vec<&str> = b.split_whitespace().collect();
    edit_distance(&a, &b)
}

fn edit_distance<T: PartialEq>(a: &[T], b: &[T]) -> usize {
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    for i in 1..=a.len() {
        let mut cur = vec![0usize; b.len() + 1];
        cur[0] = i;
        for j in 1..=b.len() {
            cur[j] = if a[i - 1] == b[j - 1] { prev[j - 1] } else { 1 + prev[j - 1].min(prev[j]).min(cur[j - 1]) };
        }
        prev = cur;
    }
    prev[b.len()]
}

/// Thai cardinal/ordinal number-word substrings, plus Arabic digits. Used to
/// flag which manifest rows are "numeric-bearing" (ages, times, quantities,
/// counts) for the ticket's requested numeric-accuracy figure - this
/// corpus's Thai references spell numbers out as words (e.g. "สามถึงสี่ขวบ",
/// "สิบห้าถึงยี่สิบนาที") rather than using digits, so numeric accuracy here
/// means "exact-match rate restricted to utterances containing a spelled-out
/// number," not digit-transcription accuracy.
const THAI_NUMBER_WORDS: &[&str] = &[
    "หนึ่ง", "เอ็ด", "สอง", "สาม", "สี่", "ห้า", "หก", "เจ็ด", "แปด", "เก้า", "สิบ", "ยี่", "ร้อย", "พัน", "หมื่น",
    "แสน", "ล้าน",
];

fn contains_number(s: &str) -> bool {
    if s.chars().any(|c| c.is_ascii_digit()) {
        return true;
    }
    THAI_NUMBER_WORDS.iter().any(|w| s.contains(w))
}

fn stats(values: &[u128]) -> (f64, u128, u128) {
    let mut v = values.to_vec();
    v.sort_unstable();
    let n = v.len();
    let mean = v.iter().sum::<u128>() as f64 / n as f64;
    let median = v[n / 2];
    let p95 = v[((n as f64 * 0.95) as usize).min(n - 1)];
    (mean, median, p95)
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let with_ngram = args.iter().any(|a| a == "--ngram");
    let alpha = args
        .iter()
        .position(|a| a == "--alpha")
        .and_then(|i| args.get(i + 1))
        .and_then(|s| s.parse::<f32>().ok())
        .unwrap_or(decode_ngram::DEFAULT_ALPHA);

    let mode_label = if with_ngram { format!("115M+ngram (alpha={alpha})") } else { "115M ASR-only".to_string() };
    let out_tsv = if with_ngram {
        "prototype-asr-onnx/bench_results_115m_ngram.tsv"
    } else {
        "prototype-asr-onnx/bench_results_115m_asr_only.tsv"
    };

    let rows = parse_manifest(MANIFEST);
    println!("loaded {} clips from {MANIFEST}", rows.len());
    println!("mode: {mode_label}");

    println!("loading Asr115m (encoder + decoder/joint ONNX sessions{})...", if with_ngram { " + ARPA LM" } else { "" });
    let t_load = Instant::now();
    let asr = Asr115m::new(with_ngram, alpha)?;
    println!("model ready in {:.1}s\n", t_load.elapsed().as_secs_f32());

    let mut out = String::from("id\tduration_s\tstt_ms\tcer_pct\twer_pct\texact\thas_number\treference\thypothesis\n");
    let mut latencies_ms: Vec<u128> = Vec::with_capacity(rows.len());
    let mut cers: Vec<f32> = Vec::with_capacity(rows.len());
    let mut wers: Vec<f32> = Vec::with_capacity(rows.len());
    let mut exact = 0usize;
    let (mut total_dist, mut total_ref_chars) = (0usize, 0usize);
    let (mut num_exact, mut num_total) = (0usize, 0usize);

    for row in &rows {
        let wav_path = Path::new(CLIP_DIR).join(&row.wav_filename);
        let samples = read_wav_16k_mono_f32(&wav_path);

        let t = Instant::now();
        let hyp = match asr.transcribe(&samples) {
            Ok(t) => t,
            Err(e) => {
                eprintln!("{}: transcribe error: {e}", row.id);
                String::new()
            }
        };
        let ms = t.elapsed().as_millis();

        let dist = char_edit_distance(&row.reference, &hyp);
        let ref_len = row.reference.chars().count().max(1);
        let cer_pct = dist as f32 / ref_len as f32 * 100.0;

        let wdist = word_edit_distance(&row.reference, &hyp);
        let ref_words = row.reference.split_whitespace().count().max(1);
        let wer_pct = wdist as f32 / ref_words as f32 * 100.0;

        let is_exact = hyp.trim() == row.reference.trim();
        if is_exact {
            exact += 1;
        }
        let has_number = contains_number(&row.reference);
        if has_number {
            num_total += 1;
            if is_exact {
                num_exact += 1;
            }
        }

        println!(
            "{:<22} {:>6}ms  cer {:>5.1}%  wer {:>6.1}%  {}{}",
            row.id,
            ms,
            cer_pct,
            wer_pct,
            if is_exact { "OK" } else { "DIFF" },
            if has_number { "  [num]" } else { "" }
        );

        latencies_ms.push(ms);
        cers.push(cer_pct);
        wers.push(wer_pct);
        total_dist += dist;
        total_ref_chars += ref_len;
        out.push_str(&format!(
            "{}\t{:.2}\t{}\t{:.1}\t{:.1}\t{}\t{}\t{}\t{}\n",
            row.id, row.duration_s, ms, cer_pct, wer_pct, is_exact, has_number, row.reference, hyp
        ));
    }

    let n = latencies_ms.len();
    let (mean_ms, median_ms, p95_ms) = stats(&latencies_ms);
    let macro_cer = cers.iter().sum::<f32>() / n as f32;
    let micro_cer = total_dist as f32 / total_ref_chars as f32 * 100.0;
    let macro_wer = wers.iter().sum::<f32>() / n as f32;

    println!("\n=== summary: {mode_label} ===");
    println!("clips: {n}   exact-match: {exact}/{n} ({:.1}%)", exact as f32 / n as f32 * 100.0);
    println!("CER vs. ground truth — micro: {micro_cer:.2}%   macro: {macro_cer:.2}%");
    println!("WER (whitespace-tokenized, see caveat in source) — macro: {macro_wer:.2}%");
    println!(
        "numeric accuracy (exact-match rate on {num_total} number-bearing clips): {num_exact}/{num_total} ({:.1}%)",
        if num_total > 0 { num_exact as f32 / num_total as f32 * 100.0 } else { 0.0 }
    );
    println!("stt latency ms — mean {mean_ms:.1}  median {median_ms}  p95 {p95_ms}");

    fs::write(out_tsv, out)?;
    println!("\nwrote per-clip results to {out_tsv}");
    Ok(())
}
