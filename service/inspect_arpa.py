import sys

path = r"C:\dev\vrc-translate-typhoon\.claude\worktrees\agent-afbb0ae63cc646ab8\service\ngram_115m\ngram_4gram_bpe2048.arpa"

with open(path, "r", encoding="utf-8", errors="strict") as f:
    lines = []
    for line in f:
        lines.append(line.rstrip("\n"))
        if line.startswith("\\2-grams:"):
            break

# find the \1-grams: marker
start = next(i for i, l in enumerate(lines) if l.startswith("\\1-grams:")) + 1
end = next(i for i, l in enumerate(lines) if l.startswith("\\2-grams:"))
gram1 = [l for l in lines[start:end] if l.strip()]
print(f"unigram line count parsed: {len(gram1)}")

specials = {}
codepoints = []
anomalies = []
for l in gram1:
    parts = l.split("\t")
    if len(parts) < 2:
        anomalies.append(("short", repr(l)))
        continue
    word = parts[1]
    if word in ("<unk>", "<s>", "</s>"):
        specials[word] = parts
        continue
    cps = [ord(c) for c in word]
    if len(cps) != 1:
        anomalies.append(("multi-char", repr(l), cps))
        continue
    codepoints.append(cps[0])

print("specials found:", list(specials.keys()))
print("num regular (1-char) unigrams:", len(codepoints))
print("num anomalies:", len(anomalies))
for a in anomalies[:20]:
    print("ANOMALY", a)

codepoints_sorted = sorted(codepoints)
print("min cp:", codepoints_sorted[0], "max cp:", codepoints_sorted[-1])
print("count distinct:", len(set(codepoints_sorted)))
# check contiguity
expected = set(range(codepoints_sorted[0], codepoints_sorted[-1] + 1))
actual = set(codepoints_sorted)
missing = sorted(expected - actual)
extra_dupe = len(codepoints_sorted) - len(actual)
print("missing from contiguous range:", missing[:50], "... total missing:", len(missing))
print("duplicate codepoints:", extra_dupe)
