"""Join existing offline benchmark annotations by ID and exact normalized source."""

import argparse, json, sqlite3, tempfile, math
from pathlib import Path
from prepare import rows, digest, SOURCES


def validate(r, a):
    if r["code_sha256"] != a.get("code_sha256"):
        raise ValueError("Source mismatch " + r["id"])
    nodes, edges, desc, ms = (a.get(k) for k in ("nodes", "edges", "description", "ms"))
    if not isinstance(nodes, list) or not isinstance(edges, list):
        raise ValueError(r["id"])
    for i, j, t in nodes:
        if not (
            type(i) == type(j) == int
            and 0 <= i < j <= len(r["code"])
            and t in ("call", "return", "other")
        ):
            raise ValueError("Node " + r["id"])
    for i, j, t in edges:
        if not (
            type(i) == type(j) == int
            and 0 <= min(i, j) <= max(i, j) < len(nodes)
            and t in ("data", "control")
        ):
            raise ValueError("Edge " + r["id"])
    if desc is not None and (not isinstance(desc, str) or not desc.strip()):
        raise ValueError("Description " + r["id"])
    if "timing_inputs" in a:
        q = a["timing_inputs"]
        for k in ("graph", "build", "generation"):
            if (
                not isinstance(q[k], (int, float))
                or not math.isfinite(q[k])
                or q[k] < 0
            ):
                raise ValueError(r["id"])
        if not nodes and (desc or q["generation"]):
            raise ValueError("Unexpected generation after graph failure")
        if q["graph"] < q["build"] or (desc and q["generation"] <= 0):
            raise ValueError(r["id"])
        return dict(
            r,
            nodes=nodes,
            edges=edges,
            description=desc,
            timing_inputs=q,
            graph_status=a["graph_status"],
            text_status=a["text_status"],
        )
    for k in "seq graph local fusion route1 route2 build".split():
        if type(ms[k]) not in (int, float) or not math.isfinite(ms[k]) or ms[k] < 0:
            raise ValueError("Timing " + r["id"])
    if ms["seq"] <= 0 or ms["build"] > ms["graph"]:
        raise ValueError("Timing " + r["id"])
    return dict(r, nodes=nodes, edges=edges, description=desc, ms=ms)


def assemble(folder, annotations):
    corpus = folder / "corpus.jsonl"
    if (
        digest(corpus)
        != json.loads((folder / "manifest.json").read_text())["corpus_sha256"]
    ):
        raise ValueError("Corpus has changed. Re-run prepare.py.")
    dest = folder / "experiment.jsonl"
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        tmp = Path(temp) / "joined"
        db = sqlite3.connect(Path(temp) / "index")
        try:
            db.execute("create table features(id text primary key, record text)")
            db.executemany(
                "insert into features values (?,?)",
                ((a["id"], json.dumps(a)) for a in rows(annotations)),
            )
            count = 0
            with tmp.open("w") as f:
                for r in rows(corpus):
                    row = db.execute(
                        "select record from features where id=?", (r["id"],)
                    ).fetchone()
                    if not row:
                        raise ValueError("Missing annotation " + r["id"])
                    f.write(json.dumps(validate(r, json.loads(row[0]))) + "\n")
                    count += 1
            if count != db.execute("select count(*) from features").fetchone()[0]:
                raise ValueError("Extra IDs")
        finally:
            db.close()
        tmp.replace(dest)
        print(dest, count)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dataset", choices=SOURCES)
    p.add_argument("annotations", type=Path)
    a = p.parse_args()
    if not a.annotations.exists():
        p.error(f"Missing annotations. Run python annotate.py {a.dataset} first.")
    assemble(Path("data/processed") / a.dataset, a.annotations)
