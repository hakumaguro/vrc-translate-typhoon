import sys
sys.stdout.reconfigure(encoding="utf-8")

ASR_ONLY = r"C:\dev\vrc-translate-typhoon\.claude\worktrees\agent-afbb0ae63cc646ab8\prototype-asr-onnx\bench_results_115m_asr_only.tsv"
NGRAM = r"C:\dev\vrc-translate-typhoon\.claude\worktrees\agent-afbb0ae63cc646ab8\prototype-asr-onnx\bench_results_115m_ngram_a05.tsv"


def load(path):
    rows = {}
    with open(path, encoding="utf-8") as f:
        f.readline()
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            parts = line.split("\t")
            cid, dur, ms, cer, wer, exact, has_num, ref, hyp = parts
            rows[cid] = {
                "ms": int(ms), "cer": float(cer), "wer": float(wer),
                "exact": exact.lower() == "true", "has_num": has_num.lower() == "true",
                "ref": ref, "hyp": hyp,
            }
    return rows


a = load(ASR_ONLY)
n = load(NGRAM)
ids = sorted(set(a) & set(n))
print(f"compared {len(ids)} clips")

regressions = [i for i in ids if a[i]["exact"] and not n[i]["exact"]]
improvements = [i for i in ids if n[i]["exact"] and not a[i]["exact"]]
both_wrong_diff = [i for i in ids if not a[i]["exact"] and not n[i]["exact"] and a[i]["hyp"] != n[i]["hyp"]]

print(f"regressions (asr-only right, +ngram wrong): {len(regressions)}")
print(f"improvements (+ngram right, asr-only wrong): {len(improvements)}")
print(f"both wrong but different hyp: {len(both_wrong_diff)}")

print("\n-- regressions --")
for i in regressions:
    print(f"{i}: ref={a[i]['ref']!r} asr_only={a[i]['hyp']!r} ngram={n[i]['hyp']!r}")

print("\n-- improvements --")
for i in improvements:
    print(f"{i}: ref={a[i]['ref']!r} asr_only={a[i]['hyp']!r} ngram={n[i]['hyp']!r}")

print("\n-- sample of both-wrong-different (first 8) --")
for i in both_wrong_diff[:8]:
    print(f"{i}: ref={a[i]['ref']!r} asr_only={a[i]['hyp']!r} ngram={n[i]['hyp']!r}")

# latency deltas
import statistics
a_lat = [a[i]["ms"] for i in ids]
n_lat = [n[i]["ms"] for i in ids]
print(f"\nmean latency asr_only={statistics.mean(a_lat):.1f}ms ngram={statistics.mean(n_lat):.1f}ms delta={statistics.mean(n_lat)-statistics.mean(a_lat):+.1f}ms")
