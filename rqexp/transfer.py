"""Reconstruct selected trees from source policy data. Never tune on target."""

from experiment import assign, scores, fit, replay, metrics
from pathlib import Path
import numpy as np
import pandas as pd
import argparse, json, torch

p = argparse.ArgumentParser()
p.add_argument("source", type=Path)
p.add_argument("target", type=Path)
p.add_argument("output", type=Path)
a = p.parse_args()
torch.set_num_threads(1)
src, out = a.source, a.output
out.mkdir(parents=True)
cfg = argparse.Namespace(**json.loads((src / "config.json").read_text()))
rows = [json.loads(line) for line in a.target.read_text().splitlines()]
if cfg.encoder == "toy" or any("split" not in r for r in rows):
    raise ValueError("Need a real source model and explicit target splits")
rows = assign(rows, out)
seen = pd.read_csv(src / "assignment.csv", dtype=str)
hashes, commits = set(seen["hash"]), set(seen.commit.dropna())
drop = {
    r["group"] for r in rows if r["hash"] in hashes or str(r.get("commit")) in commits
}
target = [r for r in rows if r["split"] == "test"]
kept = [r for r in target if r["group"] not in drop]
(out / "attrition.json").write_text(
    json.dumps(dict(test=len(target), retained=len(kept)))
)
if not kept:
    raise ValueError("No disjoint target tests")
f = scores(kept, cfg, out, src)
tr = pd.read_csv(src / "traces.csv", float_precision="round_trip")
sel = pd.read_csv(src / "rq2_rq3.csv", float_precision="round_trip")
pred = f[["id", "group"]].copy()
for name in ["M", "learned"]:
    lock = sel[(sel.method == name) & (sel.ceiling == 0.01)].iloc[0]
    if lock.status != "selected":
        raise ValueError("Source selection infeasible")
    path = "M"
    if name == "learned":
        rule = fit(
            tr[tr.split == "late"],
            tr[tr.split == "early"],
            name,
            lock.parameter,
            float((src / "scale.txt").read_text()),
        )
        path = rule(f)
    prob, cost, path = replay(f, path, name == "learned")
    pred[name], pred[name + "_ms"], pred[name + "_path"], pred[name + "_p"] = (
        prob >= lock.threshold,
        cost,
        path,
        prob,
    )
pred.to_csv(out / "decisions_0.01.csv", index=False)
f[["id", "y"]].to_csv(out / "labels.csv", index=False)
results = {}
for name in ["M", "learned"]:
    results[name] = metrics(
        f.y.to_numpy(), pred[name + "_p"].to_numpy(), pred[name].to_numpy()
    )
    print(
        name,
        metrics(f.y.to_numpy(), pred[name + "_p"].to_numpy(), pred[name].to_numpy()),
    )

pd.DataFrame(results).T.to_csv(out / "metrics.csv")
