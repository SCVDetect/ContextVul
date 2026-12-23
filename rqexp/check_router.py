"""Mechanics check on the pilot validation subset only. No test-set tuning."""

import json
import pandas as pd
import numpy as np
from pathlib import Path
from experiment import fit, PRICES, replay, threshold
from fresh import infer_router


def check(run, folder):
    f = pd.read_csv(run / "traces.csv", float_precision="round_trip")
    late, early, val = [f[f.split == s] for s in ["late", "early", "valid"]]
    grid = pd.read_csv(run / "validation.csv", float_precision="round_trip")
    results = []
    for price in PRICES:
        rule = fit(
            late, early, "learned", price, float((run / "scale.txt").read_text())
        )
        batched = rule(val)
        one = []
        for r in val.to_dict("records"):
            left, right = infer_router(rule.components[0], r)
            route = "M" if right > 0 and right >= left else ("L" if left > 0 else "S")
            if route == "L" and r["ok"] and infer_router(rule.components[1], r)[0] > 0:
                route = "LM"
            one.append(route)
        np.testing.assert_array_equal(one, batched)
        p, ms, _ = replay(val, batched)
        th, rec, fp = threshold(val.y, p, 0.01)
        row = grid[
            (grid.method == "learned")
            & (grid.ceiling == 0.01)
            & (grid.parameter == price)
        ].iloc[0]
        np.testing.assert_allclose(
            [th, rec, fp, ms.mean()], [row.threshold, row.recall, row.fpr, row.ms]
        )
        results.append(
            dict(
                price=price,
                n=len(val),
                **{s: one.count(s) for s in ["S", "M", "L", "LM"]},
                same_actions=True,
                same_validation=True
            )
        )
    pd.DataFrame(results).to_csv(
        folder / "pilot_validation_consistency.csv", index=False
    )
    print(
        "All eight pilot price policies reproduced validation actions, thresholds and replay costs."
    )


if __name__ == "__main__":
    check(Path("runs/pilot/17"), Path("results/pilot/17/rq3"))
