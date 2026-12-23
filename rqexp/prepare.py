"""Reproducible corpus manifests. Raw source never gets compiled or executed."""

import csv, hashlib, json, re, subprocess, argparse, math
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
import pyarrow.parquet as pq

SOURCES = {
    "devign": "google/code_x_glue_cc_defect_detection/resolve/69bd48c03223c2104342acd9a807caf61ac3efb8",
    "reveal": "claudios/ReVeal/resolve/71f62e1e6e2053173e7de31a342d2c38b3fe2dcc",
    "primevul": "colin/PrimeVul/resolve/4fd7158322872d711e90f091dbd8673ef32cb1be",
}
SPLITS = ["test", "val", "train"]


def files(name):
    for split in SPLITS:
        key = (
            ("valid" if name == "primevul" else "validation")
            if split == "val"
            else split
        )
        file = (
            f"primevul_{key}.jsonl"
            if name == "primevul"
            else f"data/{key}-00000-of-00001.parquet"
        )
        yield split, "https://huggingface.co/datasets/" + SOURCES[
            name
        ] + "/" + file, Path("data/raw") / name / (key + Path(file).suffix)


from corpus import normalize, fingerprint
from itertools import islice
from tempfile import TemporaryDirectory
import shutil


def digest(p):
    sha = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def fetch(url, p):
    checks = {
        k: h
        for h, k in (
            line.split() for line in Path("checksums.txt").read_text().splitlines()
        )
    }
    expected = checks[str(p)]
    p.parent.mkdir(parents=True, exist_ok=True)
    file = p if p.exists() else Path(str(p) + ".part")
    if file != p:
        subprocess.run(
            [
                "curl",
                "-fLsS",
                "--retry",
                "3",
                "--connect-timeout",
                "30",
                url,
                "-o",
                str(file),
            ],
            check=True,
        )
    if digest(file) != expected:
        raise ValueError(f"Checksum failed for {file}. Move it aside before retrying.")
    if file != p:
        file.replace(p)
    return dict(url=url, sha256=expected)


def rows(p):
    if p.suffix == ".parquet":
        for b in pq.ParquetFile(p).iter_batches(batch_size=512):
            yield from b.to_pylist()
    else:
        with p.open(encoding="utf8") as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)


def prepare(name):
    folder = Path("data/processed") / name
    folder.parent.mkdir(parents=True, exist_ok=True)
    tokpath = Path("tools/tokenizer.json")
    meta = {
        "tokenizer": fetch(
            "https://huggingface.co/roberta-base/resolve/main/tokenizer.json", tokpath
        )
    }
    tok = Tokenizer.from_file(str(tokpath))
    tok.no_truncation()
    tok.no_padding()
    parent = {}

    def root(x):
        parent.setdefault(x, x)
        while x != parent[x]:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    with TemporaryDirectory(dir=folder.parent) as tmp:
        d = Path(tmp)
        stats = {}
        first = {}
        for rank, (split, url, p) in enumerate(files(name)):
            meta[split] = fetch(url, p)
            counts = stats[split] = dict(
                raw=0,
                empty=0,
                overlap=0,
                kept=0,
                positive=0,
                negative=0,
                overflow=0,
                missing_commit=0,
            )
            with (d / (split + ".tmp")).open("w") as f:
                for i, r in enumerate(rows(p)):
                    counts["raw"] += 1
                    text = normalize(r.get("func", r.get("functionSource")))
                    if not text.strip():
                        counts["empty"] += 1
                        continue
                    y = r.get("target", r.get("label"))
                    if y not in (0, 1, "0", "1"):
                        raise ValueError((name, split, i, y))
                    project = str(r.get("project") or "")
                    commit = (
                        project.lower() + "@" + str(r["commit_id"])
                        if r.get("commit_id")
                        else None
                    )
                    h = fingerprint(text)
                    first.setdefault(h, rank)
                    if commit:
                        parent[root(h)] = root(commit)
                    rec = dict(
                        id=f"{name}-{split}-{i}",
                        code=text,
                        y=int(y),
                        split="valid" if split == "val" else split,
                        project=project,
                        commit=commit,
                        hash=h,
                        release_hash=r.get("hash"),
                        code_sha256=hashlib.sha256(text.encode()).hexdigest(),
                    )
                    f.write(json.dumps(rec) + "\n")
            print(name, split, "indexed", counts["raw"], flush=True)
        priority = {}
        for h, rank in first.items():
            priority.setdefault(root(h), rank)
        with (d / "corpus.jsonl").open("w") as allrows:
            for rank, split in enumerate(SPLITS):
                counts = stats[split]
                lengths = []
                source = rows(d / (split + ".tmp"))
                with (d / (split + ".jsonl")).open("w") as out, (
                    d / (split + ".csv")
                ).open("w", newline="") as index:
                    keys = "id y tokens group hash project commit split code_sha256".split()
                    writer = csv.DictWriter(
                        index, fieldnames=keys, extrasaction="ignore"
                    )
                    writer.writeheader()
                    while batch := list(islice(source, 256)):
                        kept = [r for r in batch if priority[root(r["hash"])] == rank]
                        counts["overlap"] += len(batch) - len(kept)
                        if not kept:
                            continue
                        for r, e in zip(
                            kept,
                            tok.encode_batch(
                                [r["code"] for r in kept], add_special_tokens=False
                            ),
                        ):
                            n = len(e.ids)
                            r.update(tokens=n, group=root(r["hash"]))
                            writer.writerow(r)
                            line = json.dumps(r) + "\n"
                            allrows.write(line)
                            out.write(line)
                            counts["kept"] += 1
                            counts["positive" if r["y"] else "negative"] += 1
                            counts["overflow"] += int(n > 510)
                            counts["missing_commit"] += int(not r["commit"])
                            lengths.append(n)
                (d / (split + ".tmp")).unlink()
                if not lengths:
                    raise ValueError(f"Empty {split}")
                counts.update(
                    dataset=name,
                    split=split,
                    median_tokens=float(np.median(lengths)),
                    prevalence=counts["positive"] / len(lengths),
                )
                print(counts, flush=True)
        meta["corpus_sha256"] = digest(d / "corpus.jsonl")
        (d / "manifest.json").write_text(json.dumps(meta, indent=2))
        (d / "stats.json").write_text(json.dumps(list(stats.values())[::-1], indent=2))
        folder.mkdir(exist_ok=True)
        for p in d.iterdir():
            p.replace(folder / p.name)
    import pandas as pd

    result = Path("results/datasets")
    result.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(
        [
            r
            for p in sorted(folder.parent.glob("*/stats.json"))
            for r in json.loads(p.read_text())
        ]
    )
    df.to_csv(result / "splits.csv", index=False)
    (result / "splits.tex").write_text(
        df[["dataset", "split", "kept", "positive", "negative", "overflow"]].to_latex(
            index=False, escape=True
        )
    )


if __name__ == "__main__":
    import sys

    for name in sys.argv[1:] or SOURCES:
        prepare(name)
