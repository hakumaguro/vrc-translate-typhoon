// Issue #22 (child of #12): causal/chunked-decode sanity check for #18's
// whole-utterance benchmark of Candidate B (typhoon-ai/typhoon-asr-streaming-nemotron-0.6b).
// Same 67-clip corpus and scoring methodology as examples/asr_bench_nemotron.rs
// (#18) and examples/asr_bench.rs (#11's baseline), run through
// src/asr/decode_nemotron_chunked.rs's windowed/causal decode loop instead of
// the whole-utterance one-shot loop - see that file's module docs for the
// full methodology and caveats.
//
// Run from the repo root: cargo run --release --example asr_bench_nemotron_chunked
#[path = "../src/asr/decode_nemotron_chunked.rs"]
mod decode_nemotron_chunked;

use decode_nemotron_chunked::ChunkedNemotronAsr;
use std::fs;
use std::path::Path;
use std::time::Instant;

const MANIFEST: &str = "prototype-asr-onnx/testclips/manifest.tsv";
const CLIP_DIR: &str = "prototype-asr-onnx/testclips";
const OUT_TSV: &str = "prototype-asr-onnx/bench_results_nemotron_chunked.tsv";
const MODEL_DIR: &str = "service/typhoon_export_nemotron";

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

fn char_edit_distance(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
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

fn word_edit_distance(a: &str, b: &str) -> usize {
    let a: Vec<&str> = a.split_whitespace().collect();
    let b: Vec<&str> = b.split_whitespace().collect();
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

fn extract_digit_runs(s: &str) -> Vec<&str> {
    let mut runs = Vec::new();
    let mut start: Option<usize> = None;
    let mut last_end = 0;
    for (i, c) in s.char_indices() {
        if c.is_ascii_digit() {
            if start.is_none() {
                start = Some(i);
            }
            last_end = i + c.len_utf8();
        } else if let Some(s0) = start.take() {
            runs.push(&s[s0..last_end]);
        }
    }
    if let Some(s0) = start {
        runs.push(&s[s0..last_end]);
    }
    runs
}

fn main() -> anyhow::Result<()> {
    let rows = parse_manifest(MANIFEST);
    println!("loaded {} clips from {MANIFEST}", rows.len());

    let model_dir = Path::new(MODEL_DIR);
    println!("loading ChunkedNemotronAsr candidate from {MODEL_DIR} ...");
    let t_load = Instant::now();
    let asr = ChunkedNemotronAsr::new(model_dir)?;
    println!("model ready in {:.1}s\n", t_load.elapsed().as_secs_f32());

    let mut out = String::from(
        "id\tduration_s\tstt_ms\tn_chunks\tmean_chunk_ms\tcer_pct\twer_pct\texact\tnumeric_ok\treference\thypothesis\n",
    );
    let mut latencies_ms: Vec<u128> = Vec::with_capacity(rows.len());
    let mut per_chunk_ms_all: Vec<u128> = Vec::new();
    let mut cers: Vec<f32> = Vec::with_capacity(rows.len());
    let mut exact = 0usize;
    let (mut total_dist, mut total_ref_chars) = (0usize, 0usize);
    let (mut total_word_dist, mut total_ref_words) = (0usize, 0usize);
    let mut numeric_total = 0usize;
    let mut numeric_ok = 0usize;

    for row in &rows {
        let wav_path = Path::new(CLIP_DIR).join(&row.wav_filename);
        let samples = read_wav_16k_mono_f32(&wav_path);

        let t = Instant::now();
        let result = match asr.transcribe_chunked(&samples) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("{}: transcribe error: {e}", row.id);
                decode_nemotron_chunked::ChunkedResult { hypothesis: String::new(), n_chunks: 0, chunk_ms: vec![] }
            }
        };
        let ms = t.elapsed().as_millis();
        let hyp = result.hypothesis;
        let mean_chunk_ms = if result.n_chunks > 0 {
            result.chunk_ms.iter().sum::<u128>() as f64 / result.n_chunks as f64
        } else {
            0.0
        };
        per_chunk_ms_all.extend(&result.chunk_ms);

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

        let ref_digit_runs = extract_digit_runs(&row.reference);
        let numeric_ok_clip = if ref_digit_runs.is_empty() { true } else { ref_digit_runs.iter().all(|run| hyp.contains(run)) };
        if !ref_digit_runs.is_empty() {
            numeric_total += 1;
            if numeric_ok_clip {
                numeric_ok += 1;
            }
        }

        println!(
            "{:<22} {:>6}ms  chunks {:>3}  cer {:>5.1}%  wer {:>5.1}%  {}",
            row.id, ms, result.n_chunks, cer_pct, wer_pct, if is_exact { "OK" } else { "DIFF" }
        );

        latencies_ms.push(ms);
        cers.push(cer_pct);
        total_dist += dist;
        total_ref_chars += ref_len;
        total_word_dist += word_dist;
        total_ref_words += ref_words;
        out.push_str(&format!(
            "{}\t{:.2}\t{}\t{}\t{:.1}\t{:.1}\t{:.1}\t{}\t{}\t{}\t{}\n",
            row.id, row.duration_s, ms, result.n_chunks, mean_chunk_ms, cer_pct, wer_pct, is_exact, numeric_ok_clip, row.reference, hyp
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

    per_chunk_ms_all.sort_unstable();
    let nc = per_chunk_ms_all.len().max(1);
    let chunk_mean = per_chunk_ms_all.iter().sum::<u128>() as f64 / nc as f64;
    let chunk_median = if per_chunk_ms_all.is_empty() { 0 } else { per_chunk_ms_all[nc / 2] };
    let chunk_p95 = if per_chunk_ms_all.is_empty() { 0 } else { per_chunk_ms_all[((nc as f64 * 0.95) as usize).min(nc - 1)] };

    println!("\n=== summary: Candidate B chunked/causal (typhoon-asr-streaming-nemotron-0.6b) ===");
    println!("clips: {n}   exact-match: {exact}/{n} ({:.1}%)", exact as f32 / n as f32 * 100.0);
    println!("CER vs. ground truth — micro (aggregate): {micro_cer:.2}%   macro (mean of per-clip %): {macro_cer:.2}%");
    println!("WER vs. ground truth — micro (aggregate): {micro_wer:.2}%");
    println!(
        "numeric accuracy (digit runs preserved): {numeric_ok}/{numeric_total} ({:.1}%) [{} clips had no digits]",
        if numeric_total > 0 { numeric_ok as f32 / numeric_total as f32 * 100.0 } else { 100.0 },
        n - numeric_total
    );
    println!("stt latency ms (per clip, total) — mean {mean_ms:.1}  median {median_ms}  p95 {p95_ms}");
    println!(
        "stt latency ms (per windowed encoder call) — mean {chunk_mean:.1}  median {chunk_median}  p95 {chunk_p95}  (n={} calls across {n} clips)",
        per_chunk_ms_all.len()
    );

    fs::write(OUT_TSV, out)?;
    println!("\nwrote per-clip results to {OUT_TSV}");
    Ok(())
}
