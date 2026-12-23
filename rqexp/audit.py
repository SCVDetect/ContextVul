"""Cross-partition near-duplicate audit. Requires the original input and assignment."""

from collections import Counter, defaultdict
import csv, json, re, sys

data, assignment, output = sys.argv[1:]
with open(assignment) as f:
    parts = {r["id"]: r["split"] for r in csv.DictReader(f)}
freq = Counter()
grams = {}
with open(data) as f:
    for line in f:
        r = json.loads(line)
        i = str(r["id"])
        if parts[i] == "removed":
            continue
        tokens = re.findall(
            r""""(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|//[^\n]*|/\*[\s\S]*?\*/|\w+|\S""",
            r["code"],
        )
        tokens = [t for t in tokens if not t.startswith(("//", "/*"))]
        grams[i] = {tuple(tokens[j : j + 5]) for j in range(len(tokens) - 4)}
        freq.update(grams[i])
index = defaultdict(list)
with open(output, "x", newline="") as f:
    w = csv.writer(f)
    w.writerow(["id1", "id2", "split1", "split2", "jaccard"])
    for i, a in grams.items():
        if not a:
            continue
        prefix = sorted(a, key=lambda g: (freq[g], g))[: len(a) // 10 + 1]
        for j in {k for g in prefix for k in index[g]}:
            b = grams[j]
            if parts[i] == parts[j] or 10 * min(len(a), len(b)) < 9 * max(
                len(a), len(b)
            ):
                continue
            score = len(a & b) / len(a | b)
            if score >= 0.9:
                w.writerow([i, j, parts[i], parts[j], score])
        for g in prefix:
            index[g].append(i)
