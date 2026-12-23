"""Known synthetic counts check for paired resampling, no study inputs."""

from pathlib import Path
from tempfile import TemporaryDirectory
import os
import numpy as np
import pandas as pd
from paired_stats import summarize


def test():
    clocks = []
    for seed in range(5):
        d = Path("runs/fixture") / str(seed)
        d.mkdir(parents=True)
        dst = Path("results/fixture") / str(seed) / "rq2/fresh"
        dst.mkdir(parents=True)
        ids = list(range(100))
        y = [i % 2 for i in ids]
        pd.DataFrame(dict(id=ids, y=y)).to_csv(d / "labels.csv", index=False)
        for rep in range(5):
            for method, wall in [("M", 100), ("learned", 80)]:
                clocks.append(
                    dict(
                        seed=seed,
                        repeat=rep,
                        batch=10,
                        regime="cold",
                        method=method,
                        wall_ms=wall,
                        alert_mismatches=0,
                    )
                )
                pd.DataFrame(dict(id=ids, group=ids, alert=y)).to_csv(
                    dst / f"cold_10_{rep}_{method}.csv", index=False
                )
    summarize("fixture", list(range(5)), "rq2", Path("."), pd.DataFrame(clocks), 100)
    z = pd.read_csv("bounds.csv").iloc[0]
    assert (
        z.ratio == z.ratio_upper95 == 0.8
        and z.recall_delta == 0
        and z.positive_groups == 50
    )
    assert not z.margins_met and "boundary FPR" in z["flags"]
    print("Paired clock and boundary checks passed")


if __name__ == "__main__":
    old = Path.cwd()
    with TemporaryDirectory() as d:
        try:
            os.chdir(d)
            test()
        finally:
            os.chdir(old)
