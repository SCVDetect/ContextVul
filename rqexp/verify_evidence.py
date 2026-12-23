"""Checks completeness and arithmetic independently of the experiment runner."""

import argparse, json, hashlib
import numpy as np
import pandas as pd
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check(root, q):
    d = root / q / "fresh"
    meta = json.loads((d / "environment.json").read_text())
    require((d / "COMPLETE").read_text() == meta["order"], "Missing completion marker")
    truth = pd.read_csv(root / "rq2/labels.csv").set_index("id")
    expected = hashlib.sha256(
        json.dumps(list(truth.index), sort_keys=True, allow_nan=False).encode()
    ).hexdigest()
    require(expected == meta["order"], "Workload changed")
    clocks = pd.read_csv(d / "clocks.csv")
    pairs = pd.read_csv(d / "paired.csv")
    methods = {"M", "overflowM"}
    if not (d / "INFEASIBLE.txt").exists():
        methods.add("learned")
    for (regime, batch), v in clocks.groupby(["regime", "batch"]):
        require(set(v["repeat"]) == set(range(meta["repeats"])), "Missing repeats")
        for rep, w in v.groupby("repeat"):
            require(
                set(w.method) == methods and len(w) == len(methods),
                "Incomplete arm pair",
            )
            require(set(w.order) == {expected}, "Different input order")
            for row in w.itertuples():
                z = pd.read_csv(
                    d / f"{regime}_{batch}_{rep}_{row.method}.csv"
                ).set_index("id")
                require(
                    z.index.is_unique and z.index.equals(truth.index),
                    "Missing or reordered row",
                )
                require(z.prob.between(0, 1).all(), "Invalid probability")
                require(
                    (z.request == (z.path != "S")).all(), "Stop submitted a request"
                )
                require((~z.gen | z.request).all(), "Description without graph")
                require(
                    z.request.sum() == row.requests and z.gen.sum() == row.generations,
                    "Counter mismatch",
                )
                require(
                    row.wall_ms > 0 and row.n == len(truth),
                    "Invalid elapsed time or denominator",
                )
                if row.method == "M":
                    require(z.request.all(), "Incomplete direct workload")
                if regime == "warm":
                    require(row.build_units == 0, "Unexpected warm rebuild")
                pos = truth.y == 1
                np.testing.assert_allclose(
                    [row.recall, row.fpr], [z.alert[pos].mean(), z.alert[~pos].mean()]
                )
            t = w.set_index("method").wall_ms
            for name in methods - {"M"}:
                pair = pairs[
                    (pairs.regime == regime)
                    & (pairs.batch == batch)
                    & (pairs["repeat"] == rep)
                    & (pairs.method == name)
                ]
                require(len(pair) == 1, "Missing paired comparison")
                z = pair.iloc[0]
                np.testing.assert_allclose(
                    [z.saved_ms, z.time_ratio, z.saved_pct],
                    [t.M - t[name], t[name] / t.M, 100 * (1 - t[name] / t.M)],
                )
    print(q, len(clocks), "timed workloads verified", sorted(methods))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dataset", choices=["devign", "reveal", "primevul", "pilot"])
    p.add_argument("--seed", type=int, default=17)
    p.add_argument(
        "--questions", nargs="+", choices=["rq2", "rq4"], default=["rq2", "rq4"]
    )
    a = p.parse_args()
    for q in a.questions:
        check(Path("results") / a.dataset / str(a.seed), q)
