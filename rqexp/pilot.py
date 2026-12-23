"""Mechanics check only. No official validation/test rows or model selection evidence."""

from prepare import rows, Path, digest
import json, random


def make():
    d = Path("data/processed/pilot")
    d.mkdir(exist_ok=True, parents=True)
    records = [
        r
        for r in rows(Path("data/processed/devign/corpus.jsonl"))
        if r["split"] == "train" and r["code"].count("\n") >= 3
    ]
    random.Random(17).shuffle(records)
    seen = set()
    out = d / "corpus.jsonl"
    with out.open("w") as f:
        for part, count in [
            ("head", 16),
            ("cal", 12),
            ("late", 8),
            ("early", 8),
            ("valid", 8),
            ("test", 8),
        ]:
            for i in range(count):
                y = i % 2
                lo, hi = [(0, 255), (255, 510), (510, 1020), (1020, 1500)][i // 2 % 4]
                r = next(
                    r
                    for r in records
                    if r["group"] not in seen and r["y"] == y and lo < r["tokens"] <= hi
                )
                seen.add(r["group"])
                f.write(json.dumps(dict(r, pilot_partition=part)) + "\n")
    (d / "manifest.json").write_text(
        json.dumps(
            dict(corpus_sha256=digest(out), source="Devign training only", pilot=True)
        )
    )
    print("Pilot rows", len(seen))


if __name__ == "__main__":
    make()
