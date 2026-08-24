"""One-off: extract a batch of utterance-level test clips + reference text
from the C-COST corpus TextGrid/wav for wayfinder ticket #3's Rust-vs-Python
parity + accuracy check. Groups word-level ORT-MAU intervals into utterances
(silence gap >= UTT_GAP splits an utterance), matching roughly how this
project's own VAD segments speech."""
import os
import re
import sys

import librosa
import soundfile as sf

sys.stdout.reconfigure(encoding="utf-8")

SRC_DIR = r"C:\Users\sopha\Downloads\C-COST\C-COST\1"
OUT_DIR = "../prototype-asr-onnx/testclips"
os.makedirs(OUT_DIR, exist_ok=True)

UTT_GAP = 0.4  # seconds of silence that splits an utterance
MIN_DUR = 0.5
MAX_DUR = 10.0


def parse_textgrid_intervals(path):
    """Only the ORT-MAU tier (item [1]) - the file also carries a phone-level
    MAU tier and others; a blind whole-file regex mixes phonetic transcripts
    and [spk]/<usb> noise tags into what should be orthographic Thai."""
    text = open(path, encoding="utf-8").read()
    first_item = text.index("item [1]:")
    second_item_marker = re.search(r"item \[2\]:", text[first_item:])
    tier1_text = text[first_item : first_item + second_item_marker.start()] if second_item_marker else text[first_item:]
    assert 'name = "ORT-MAU"' in tier1_text, "tier 1 is not ORT-MAU as expected"

    intervals = []
    for m in re.finditer(
        r'xmin = ([\d.]+)\s+xmax = ([\d.]+)\s+text = "([^"]*)"', tier1_text
    ):
        intervals.append((float(m.group(1)), float(m.group(2)), m.group(3)))
    return intervals


def group_utterances(intervals):
    utts = []
    cur = []
    for xmin, xmax, text in intervals:
        if text.strip() == "":
            gap = xmax - xmin
            if gap >= UTT_GAP and cur:
                utts.append(cur)
                cur = []
            continue
        cur.append((xmin, xmax, text))
    if cur:
        utts.append(cur)
    result = []
    for u in utts:
        start = u[0][0]
        end = u[-1][1]
        dur = end - start
        ref = "".join(t for _, _, t in u)
        if "[" in ref or "<" in ref:
            continue  # [spk]/<usb> noise/overlap tags - not a clean transcript
        if MIN_DUR <= dur <= MAX_DUR:
            result.append((start, end, ref))
    return result


manifest = []
files = ["ccost_S1_ST_123", "ccost_S1_INT_1", "ccost_S1_INT_2", "ccost_S1_INT_3", "ccost_S1_INT_4", "ccost_S1_WL_12", "ccost_S1_WL_34"]
per_file_limit = 15

for base in files:
    wav_path = os.path.join(SRC_DIR, base + ".wav")
    tg_path = os.path.join(SRC_DIR, base + ".TextGrid")
    intervals = parse_textgrid_intervals(tg_path)
    utts = group_utterances(intervals)
    print(f"{base}: {len(utts)} candidate utterances", file=sys.stderr)
    # spread picks across the file rather than just the first N
    step = max(1, len(utts) // per_file_limit)
    picked = utts[::step][:per_file_limit]
    for i, (start, end, ref) in enumerate(picked):
        name = f"{base}_u{i}"
        out_wav = os.path.join(OUT_DIR, name + ".wav")
        y, sr = librosa.load(wav_path, sr=16000, mono=True, offset=start, duration=end - start)
        sf.write(out_wav, y, 16000, subtype="PCM_16")
        manifest.append((name, out_wav, ref, end - start))
        print(f"  {name}: {end-start:.2f}s ref={ref!r}")

with open(os.path.join(OUT_DIR, "manifest.tsv"), "w", encoding="utf-8") as f:
    for name, path, ref, dur in manifest:
        f.write(f"{name}\t{path}\t{ref}\t{dur:.2f}\n")

print(f"\nwrote {len(manifest)} clips to {OUT_DIR}/manifest.tsv")
