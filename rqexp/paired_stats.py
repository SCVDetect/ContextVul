"""Preserve method pairs, resample seeds and connected groups, separately resample clocks."""

import pandas as pd, numpy as np
from pathlib import Path


def summarize(ds, seeds, q, folder, clocks, draws=10000):
    rng = np.random.default_rng(17)
    results = []
    for (regime, batch), frame in clocks.groupby(["regime", "batch"]):
        wide = frame.pivot(
            index=["seed", "repeat"], columns="method", values="wall_ms"
        )[["learned", "M"]]
        if (
            set(frame.seed) != set(seeds)
            or wide.isna().any().any()
            or (wide <= 0).any().any()
        ):
            raise ValueError("Missing or invalid clocks")
        blocks = []
        arrays = []
        unstable = False
        mismatched_graph = False
        for seed in seeds:
            run = Path("runs") / ds / str(seed)
            fresh = Path("results") / ds / str(seed) / q / "fresh"
            truth = pd.read_csv(run / "labels.csv").set_index("id")
            times = wide.loc[seed]
            blocks.append(times.to_numpy())
            reference = None
            for rep in times.index:

                def read(method):
                    d = pd.read_csv(
                        fresh / f"{regime}_{batch}_{rep}_{method}.csv"
                    ).set_index("id")
                    if not d.index.equals(truth.index) or not d.index.is_unique:
                        raise ValueError("Order or coverage mismatch")
                    return d

                left, right = read("learned"), read("M")
                if not left.group.equals(right.group):
                    raise ValueError("Group mismatch")
                if "graph_digest" in left:
                    keep = left.request
                    mismatched_graph |= not left.loc[keep, "graph_digest"].equals(
                        right.loc[keep, "graph_digest"]
                    )
                z = np.stack([left.alert, right.alert], axis=1).astype(int)
                if reference is None:
                    reference = z
                elif not np.array_equal(reference, z):
                    unstable = True
            if arrays and not key.equals(left.group):
                raise ValueError("Group order differs")
            key = left.group
            y = truth.y.to_numpy()
            a, b = reference.T
            arrays.append(
                pd.DataFrame(
                    dict(
                        pos=y,
                        neg=1 - y,
                        delta=y * (a - b),
                        policy=(1 - y) * a,
                        direct=(1 - y) * b,
                        detected=y * b,
                    ),
                    index=truth.index,
                )
                .groupby(key)
                .sum()
                .to_numpy()
            )
        x = np.stack(arrays)
        v = np.stack(blocks)
        s, g, _ = x.shape
        r = v.shape[1]
        positive_groups = int((x[0, :, 0] > 0).sum())
        prediction = []
        ratios = []
        for _ in range(draws):
            ss = rng.integers(s, size=s)
            groups = rng.integers(g, size=g)
            pos, neg, delta, policy, base, hits = x[ss].sum(0)[groups].sum(0)
            if pos and neg:
                prediction.append([delta / pos, policy / neg, base / neg])
            pair = v[rng.integers(s, size=(s, 1)), rng.integers(r, size=(s, r))].sum(
                (0, 1)
            )
            ratios.append(pair[0] / pair[1])
        low, up, baseup = [np.nan] * 3
        if prediction:
            low = np.quantile(prediction, 0.05, axis=0)[0]
            up, baseup = np.quantile(prediction, 0.95, axis=0)[1:]
        high = np.quantile(ratios, 0.95)
        pos, neg, delta, fp, base, hits = x.sum((0, 1))
        flags = []
        if mismatched_graph:
            flags.append("graph identities differ between arms")
        if unstable:
            flags.append("predictions varied across repeats")
        if positive_groups < 30:
            flags.append("fewer than 30 positive groups")
        if s < 5 or r < 5:
            flags.append("fewer than five seeds or repeats")
        if len(prediction) != draws:
            flags.append("undefined resamples")
        if hits == 0:
            flags.append("direct recall zero")
        if base == 0 or fp == 0:
            flags.append("boundary FPR requires independent sensitivity analysis")
        if (frame.alert_mismatches > 0).any():
            flags.append("fresh alerts differ from replay")
        results.append(
            dict(
                regime=regime,
                batch=batch,
                seeds=s,
                repeats=r,
                groups=g,
                positive_groups=positive_groups,
                recall_delta=delta / pos,
                recall_delta_lower95=low,
                policy_fpr=fp / neg,
                policy_fpr_upper95=up,
                direct_fpr=base / neg,
                direct_fpr_upper95=baseup,
                ratio=v[:, :, 0].sum() / v[:, :, 1].sum(),
                ratio_upper95=high,
                undefined=draws - len(prediction),
                flags=" | ".join(flags),
                margins_met=bool(
                    low > -0.02
                    and up <= 0.01
                    and baseup <= 0.01
                    and high < 1
                    and not flags
                ),
            )
        )
    pd.DataFrame(results).to_csv(folder / "bounds.csv", index=False)
