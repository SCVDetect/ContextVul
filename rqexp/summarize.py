"""Small paper tables and descriptive paired time ratios, separate from inference."""

from pathlib import Path
import pandas as pd
import argparse


def write(df, folder, name):
    df.to_csv(folder / (name + ".csv"), index=False)
    (folder / (name + ".tex")).write_text(
        df.to_latex(index=False, escape=True, float_format="%.4f", na_rep="--")
    )


def tables(root, q):
    d = root / q
    if q == "rq1":
        z = pd.read_csv(d / "transitions.csv")
        write(
            z[(z.band == "all")][
                ["start", "end", "label", "n", "corrected", "introduced"]
            ],
            d,
            "table_changes",
        )
    if q in ("rq2", "rq3"):
        z = pd.read_csv(d / "comparisons.csv")
        write(
            z[z.ceiling == 0.01][
                ["method", "status", "recall", "fpr", "F1", "AP", "MCC", "replay_ms"]
            ],
            d,
            "table_replay",
        )
    if q in ("rq2", "rq4") and (d / "fresh/COMPLETE").exists():
        x = pd.read_csv(d / "fresh/clocks.csv")
        out = []
        for (regime, batch), g in x.groupby(["regime", "batch"]):
            direct = g[g.method == "M"].sort_values("repeat")
            for name in sorted(set(g.method) - {"M"}):
                method = g[g.method == name].sort_values("repeat")
                ratio = method.wall_ms.sum() / direct.wall_ms.sum()
                out.append(
                    dict(
                        regime=regime,
                        batch=batch,
                        method=name,
                        repeats=len(method),
                        direct_s=direct.wall_ms.mean() / 1000,
                        method_s=method.wall_ms.mean() / 1000,
                        saved_s=(direct.wall_ms.mean() - method.wall_ms.mean()) / 1000,
                        saved_pct=100 * (1 - ratio),
                        recall_delta=method.recall.mean() - direct.recall.mean(),
                        fpr=method.fpr.mean(),
                        input_coverage=method.n.sum() / direct.n.sum(),
                    )
                )
        write(pd.DataFrame(out), d, "table_measured")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dataset", choices=["devign", "reveal", "primevul", "pilot"])
    p.add_argument("--seed", type=int, default=17)
    a = p.parse_args()
    for q in ("rq1", "rq2", "rq3", "rq4"):
        tables(Path("results") / a.dataset / str(a.seed), q)
