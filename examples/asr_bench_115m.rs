// Issue #16 (child of #12): same offline whole-utterance benchmark as
// examples/asr_bench.rs (issue #11's Build B), but pointed at
// service/typhoon_export_115m/ - a candidate export of
// typhoon-ai/typhoon-asr-streaming-115m (a direct finetune of the production
// typhoon-ai/typhoon-asr-realtime, confirmed a clean drop-in: identical
// encoder/decoder-joint input/output tensor names and shapes, same 2048-token
// vocab) instead of the production service/typhoon_export/. Uses
// TyphoonAsr::new_from_files (src/asr/mod.rs) rather than TyphoonAsr::new()
// so the production model-lookup path is untouched.
//
// Run from the repo root: cargo run --release --example asr_bench_115m
#[path = "../src/asr/mod.rs"]
mod asr;

use asr::TyphoonAsr;
use std::fs;
use std::path::Path;
use std::time::Instant;

const MANIFEST: &str = "prototype-asr-onnx/testclips/manifest.tsv";
const CLIP_DIR: &str = "prototype-asr-onnx/testclips";
const OUT_TSV: &str = "prototype-asr-onnx/bench_results_115m.tsv";

const MODEL_DIR: &str = "service/typhoon_export_115m";
const ENCODER_FILE: &str = "encoder-typhoon-asr-streaming-115m.onnx";
const DECODER_JOINT_FILE: &str = "decoder_joint-typhoon-asr-streaming-115m.onnx";
const VOCAB_FILE: &str = "vocab.txt";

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
            let duration_s: f32 = cols
                .next()
                .and_then(|s| s.trim().parse().ok())
                .unwrap_or(0.0);
            // manifest paths are relative to `service/` (where extract_test_clips.py
            // ran from) - re-anchor to CLIP_DIR relative to the repo root instead of
            // trusting the stored directory.
            let wav_filename = Path::new(wav_path)
                .file_name()
                .unwrap_or_else(|| panic!("manifest row {id}: bad wav path {wav_path:?}"))
                .to_string_lossy()
                .to_string();
            Row { id, wav_filename, reference, duration_s }
        })
        .collect()
}

/// Minimal canonical-WAV chunk scan (no external crate, mirrors this repo's
/// existing hand-rolled `pcm_to_wav` encoder in src/typhoon.rs). The test
/// clips are 16 kHz mono 16-bit PCM, written by `soundfile` - a standard
/// layout, but chunks are scanned by id/size rather than fixed offsets in
/// case of extra metadata chunks.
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
        pos = body_start + size + (size % 2); // chunks are word-aligned
    }

    let data = data.unwrap_or_else(|| panic!("{}: no data chunk", path.display()));
    assert_eq!(sample_rate, 16_000, "{}: expected 16kHz, got {sample_rate}", path.display());
    assert_eq!(channels, 1, "{}: expected mono, got {channels} channels", path.display());
    assert_eq!(bits_per_sample, 16, "{}: expected 16-bit PCM, got {bits_per_sample}", path.display());

    data.chunks_exact(2)
        .map(|b| i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0)
        .collect()
}

/// Character-level Levenshtein distance (CER numerator).
fn char_edit_distance(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    for i in 1..=a.len() {
        let mut cur = vec![0usize; b.len() + 1];
        cur[0] = i;
        for j in 1..=b.len() {
            cur[j] = if a[i - 1] == b[j - 1] {
                prev[j - 1]
            } else {
                1 + prev[j - 1].min(prev[j]).min(cur[j - 1])
            };
        }
        prev = cur;
    }
    prev[b.len()]
}

/// Word-level Levenshtein distance (WER numerator). Thai has no whitespace
/// word boundaries in the corpus transcripts, so this splits on ASCII
/// whitespace only - it's a best-effort WER, reported alongside CER (which is
/// the more meaningful metric for unsegmented Thai text).
fn word_edit_distance(a: &str, b: &str) -> usize {
    let a: Vec<&str> = a.split_whitespace().collect();
    let b: Vec<&str> = b.split_whitespace().collect();
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    for i in 1..=a.len() {
        let mut cur = vec![0usize; b.len() + 1];
        cur[0] = i;
        for j in 1..=b.len() {
            cur[j] = if a[i - 1] == b[j - 1] {
                prev[j - 1]
            } else {
                1 + prev[j - 1].min(prev[j]).min(cur[j - 1])
            };
        }
        prev = cur;
    }
    prev[b.len()]
}

fn main() -> anyhow::Result<()> {
    let rows = parse_manifest(MANIFEST);
    println!("loaded {} clips from {MANIFEST}", rows.len());

    let model_dir = Path::new(MODEL_DIR);
    println!("loading TyphoonAsr candidate (typhoon-asr-streaming-115m) from {MODEL_DIR} ...");
    let t_load = Instant::now();
    let asr = TyphoonAsr::new_from_files(
        &model_dir.join(ENCODER_FILE),
        &model_dir.join(DECODER_JOINT_FILE),
        &model_dir.join(VOCAB_FILE),
    )?;
    println!("model ready in {:.1}s\n", t_load.elapsed().as_secs_f32());

    let mut out = String::from("id\tduration_s\tstt_ms\tcer_pct\twer_pct\texact\treference\thypothesis\n");
    let mut latencies_ms: Vec<u128> = Vec::with_capacity(rows.len());
    let mut cers: Vec<f32> = Vec::with_capacity(rows.len());
    let mut exact = 0usize;
    let (mut total_dist, mut total_ref_chars) = (0usize, 0usize);
    let (mut total_word_dist, mut total_ref_words) = (0usize, 0usize);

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
        let is_exact = hyp.trim() == row.reference.trim();
        if is_exact {
            exact += 1;
        }

        let word_dist = word_edit_distance(&row.reference, &hyp);
        let ref_words = row.reference.split_whitespace().count().max(1);
        let wer_pct = word_dist as f32 / ref_words as f32 * 100.0;

        println!(
            "{:<22} {:>6}ms  cer {:>5.1}%  wer {:>5.1}%  {}",
            row.id,
            ms,
            cer_pct,
            wer_pct,
            if is_exact { "OK" } else { "DIFF" }
        );

        latencies_ms.push(ms);
        cers.push(cer_pct);
        total_dist += dist;
        total_ref_chars += ref_len;
        total_word_dist += word_dist;
        total_ref_words += ref_words;
        out.push_str(&format!(
            "{}\t{:.2}\t{}\t{:.1}\t{:.1}\t{}\t{}\t{}\n",
            row.id, row.duration_s, ms, cer_pct, wer_pct, is_exact, row.reference, hyp
        ));
    }

    latencies_ms.sort_unstable();
    let n = latencies_ms.len();
    let mean_ms = latencies_ms.iter().sum::<u128>() as f64 / n as f64;
    let median_ms = latencies_ms[n / 2];
    let p95_ms = latencies_ms[((n as f64 * 0.95) as usize).min(n - 1)];
    let macro_cer = cers.iter().sum::<f32>() / n as f32;
    let micro_cer = total_dist as f32 / total_ref_chars as f32 * 100.0;
    let micro_wer = total_word_dist as f32 / total_ref_words as f32 * 100.0;

    println!("\n=== summary: Candidate A (typhoon-asr-streaming-115m, in-process Rust ASR path) ===");
    println!("clips: {n}   exact-match: {exact}/{n} ({:.1}%)", exact as f32 / n as f32 * 100.0);
    println!("CER vs. ground truth — micro (aggregate): {micro_cer:.2}%   macro (mean of per-clip %): {macro_cer:.2}%");
    println!("WER vs. ground truth — micro (aggregate): {micro_wer:.2}%");
    println!("stt latency ms — mean {mean_ms:.1}  median {median_ms}  p95 {p95_ms}");

    fs::write(OUT_TSV, out)?;
    println!("\nwrote per-clip results to {OUT_TSV}");
    Ok(())
}
