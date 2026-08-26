// Phase 1 of issue #11: runs the 67-clip Thai corpus (built for #3, still
// sitting in prototype-asr-onnx/testclips/) through the actual production
// TyphoonAsr path (src/asr.rs), scoring transcripts against manifest.tsv
// ground truth and timing each call. Companion script service/bench_client.py
// does the equivalent for the Python/NeMo fallback path (service/server.py)
// so the two TSVs can be compared.
//
// Run from the repo root: cargo run --release --example asr_bench
#[path = "../src/asr/mod.rs"]
mod asr;

use asr::TyphoonAsr;
use std::fs;
use std::path::Path;
use std::time::Instant;

const MANIFEST: &str = "prototype-asr-onnx/testclips/manifest.tsv";
const CLIP_DIR: &str = "prototype-asr-onnx/testclips";
const OUT_TSV: &str = "prototype-asr-onnx/bench_results_rust.tsv";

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

fn main() -> anyhow::Result<()> {
    let rows = parse_manifest(MANIFEST);
    println!("loaded {} clips from {MANIFEST}", rows.len());

    println!("loading TyphoonAsr (encoder + decoder/joint ONNX sessions)...");
    let t_load = Instant::now();
    let asr = TyphoonAsr::new()?;
    println!("model ready in {:.1}s\n", t_load.elapsed().as_secs_f32());

    let mut out = String::from("id\tduration_s\tstt_ms\tcer_pct\texact\treference\thypothesis\n");
    let mut latencies_ms: Vec<u128> = Vec::with_capacity(rows.len());
    let mut cers: Vec<f32> = Vec::with_capacity(rows.len());
    let mut exact = 0usize;
    let (mut total_dist, mut total_ref_chars) = (0usize, 0usize);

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

        println!(
            "{:<22} {:>6}ms  cer {:>5.1}%  {}",
            row.id,
            ms,
            cer_pct,
            if is_exact { "OK" } else { "DIFF" }
        );

        latencies_ms.push(ms);
        cers.push(cer_pct);
        total_dist += dist;
        total_ref_chars += ref_len;
        out.push_str(&format!(
            "{}\t{:.2}\t{}\t{:.1}\t{}\t{}\t{}\n",
            row.id, row.duration_s, ms, cer_pct, is_exact, row.reference, hyp
        ));
    }

    latencies_ms.sort_unstable();
    let n = latencies_ms.len();
    let mean_ms = latencies_ms.iter().sum::<u128>() as f64 / n as f64;
    let median_ms = latencies_ms[n / 2];
    let p95_ms = latencies_ms[((n as f64 * 0.95) as usize).min(n - 1)];
    let macro_cer = cers.iter().sum::<f32>() / n as f32;
    let micro_cer = total_dist as f32 / total_ref_chars as f32 * 100.0;

    println!("\n=== summary: Build B (in-process Rust ASR, src/asr.rs) ===");
    println!("clips: {n}   exact-match: {exact}/{n} ({:.1}%)", exact as f32 / n as f32 * 100.0);
    println!("CER vs. ground truth — micro (aggregate, comparable to #3's 88.4% figure): {micro_cer:.2}%   macro (mean of per-clip %): {macro_cer:.2}%");
    println!("stt latency ms — mean {mean_ms:.1}  median {median_ms}  p95 {p95_ms}");

    fs::write(OUT_TSV, out)?;
    println!("\nwrote per-clip results to {OUT_TSV}");
    Ok(())
}
