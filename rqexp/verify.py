"""Integrity checks on real processed data, without loading a neural network."""

import sys, json, hashlib
from prepare import SOURCES, Path, rows, digest


def check(name):
    folder = Path("data/processed") / name
    manifest = json.loads((folder / "manifest.json").read_text())
    path = folder / "corpus.jsonl"
    if digest(path) != manifest["corpus_sha256"]:
        raise ValueError("Corpus checksum mismatch")
    seen = {}
    ids = set()
    counts = {}
    for r in rows(path):
        split = r["split"]
        if r["id"] in ids or r["y"] not in (0, 1) or not r["tokens"]:
            raise ValueError(r["id"])
        if r["code_sha256"] != hashlib.sha256(r["code"].encode()).hexdigest():
            raise ValueError(r["id"])
        ids.add(r["id"])
        for key in ("hash", "commit", "group"):
            v = r[key]
            if v and seen.setdefault(v, split) != split:
                raise ValueError("Boundary overlap " + v)
        c = counts.setdefault(split, [0, 0, 0])
        c[0] += 1
        c[1] += r["y"]
        c[2] += int(r["tokens"] > 510)
    for d in json.loads((folder / "stats.json").read_text()):
        split = "valid" if d["split"] == "val" else d["split"]
        if (
            counts[split] != [d["kept"], d["positive"], d["overflow"]]
            or d["raw"] != d["kept"] + d["empty"] + d["overlap"]
        ):
            raise ValueError(split)
    print(name, len(ids), "records passed integrity checks")


if __name__ == "__main__":
    for name in sys.argv[1:] or SOURCES:
        check(name)
