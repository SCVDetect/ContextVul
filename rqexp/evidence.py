"""Generate evidence tables from locked decisions without changing thresholds."""

import pandas as pd, numpy as np, shutil, json
from pathlib import Path
from prepare import digest


def report(run, dest, q):
    dest.mkdir(exist_ok=True, parents=True)
    t = pd.read_csv(run / "traces.csv", float_precision="round_trip")
    t = t.loc[t.split == "test"].set_index("id")
    d = pd.read_csv(run / "decisions_0.01.csv").set_index("id")
    if not d.index.equals(t.index) or not d.index.is_unique:
        raise ValueError("Holdout mismatch")
    bins = pd.cut(
        t.n,
        [0, 255, 510, 1020, np.inf],
        labels=["1-255", "256-510", "511-1020", "1021+"],
    )
    s = pd.read_csv(run / "rq2_rq3.csv")
    files = []
    if q == "rq1":
        files = ["rq1_changes.csv", "rq1_cost.csv", "timing.csv", "scores.csv"]
        transitions = []
        for a, b in [
            ("S", "sharedW"),
            ("S", "W"),
            ("S", "L"),
            ("S", "M"),
            ("W", "L"),
            ("NoEdge", "L"),
            ("Topology", "L"),
            ("CG", "M"),
            ("L", "M"),
        ]:
            for band in ["all", *bins.cat.categories]:
                for label in [0, 1]:
                    mask = (t.y == label) & ((bins == band) if band != "all" else True)
                    u = d.loc[mask, a] == label
                    v = d.loc[mask, b] == label
                    transitions.append(
                        dict(
                            start=a,
                            end=b,
                            band=band,
                            label=label,
                            n=len(u),
                            both_correct=int((u & v).sum()),
                            corrected=int((~u & v).sum()),
                            introduced=int((u & ~v).sum()),
                            both_wrong=int((~u & ~v).sum()),
                        )
                    )
        pd.DataFrame(transitions).to_csv(dest / "transitions.csv", index=False)
        z = t.assign(
            band=bins,
            windows=np.ceil(t.n / 510).astype(int),
            retained=1 - t.r,
            changed=d.S != d.sharedW,
            paired_delta=d.sharedW.astype(int) - d.S.astype(int),
        )
        z[
            [
                "band",
                "n",
                "windows",
                "retained",
                "cosine",
                "changed",
                "paired_delta",
                "y",
                "graph_status",
                "text_status",
                "ok",
            ]
        ].to_csv(dest / "context.csv")
        z.groupby(
            ["band", "graph_status", "text_status", "ok", "y"], observed=True
        ).size().rename("count").to_csv(dest / "availability.csv")
        z.groupby("band", observed=True)[
            [
                "seq",
                "graph",
                "local",
                "fusion",
                "after_local",
                "generation",
                "cost_W",
                "cosine",
                "retained",
                "changed",
            ]
        ].median().to_csv(dest / "medians.csv")
        s[
            s.method.isin(["S", "W", "L", "Mean", "Topology", "NoEdge", "CG", "M"])
        ].to_csv(dest / "controls.csv", index=False)
    if q in ("rq2", "rq3"):
        files = ["validation.csv", "decisions_0.01.csv", "labels.csv", "length.csv"]
        if q == "rq2":
            s = s[
                s.method.isin(
                    ["S", "W", "CG", "M", "L", "learned", "overflowM", "tunedLength"]
                )
            ]
        s.to_csv(dest / "comparisons.csv", index=False)
        paths = []
        for method in s.method.unique():
            if method not in d:
                continue
            correct = d[method] == t.y
            v = pd.DataFrame(
                dict(
                    band=bins,
                    path=d[method + "_path"],
                    positive=t.y,
                    correct=correct,
                    fn=(~correct) & (t.y == 1),
                    fp=(~correct) & (t.y == 0),
                    corrected=correct & (d.S != t.y),
                    introduced=(~correct) & (d.S == t.y),
                    ms=d[method + "_ms"],
                )
            )
            groups = v.groupby(["band", "path"], observed=True)
            out = groups.sum()
            out["n"] = groups.size()
            paths.append(out.reset_index().assign(method=method))
        pd.concat(paths).to_csv(dest / "paths.csv", index=False)
        if "learned" in d:
            p = d.learned_path
            x = pd.DataFrame(
                dict(
                    band=bins,
                    positive=t.y,
                    stop=p == "S",
                    correct_stop=(p == "S") & (d.learned == t.y),
                    false_negative_stop=(p == "S") & (d.learned != t.y) & (t.y == 1),
                    direct=p == "M",
                    localization=p.isin(["L", "LM"]),
                    continue_after_L=p == "LM",
                    no_anchor_or_graph=p.isin(["L", "LM"]) & ~t.ok,
                    localization_ms=p.isin(["L", "LM"]) * t.local,
                    saved_replay_ms=d.M_ms - d.learned_ms,
                    missed_vs_full=(t.y == 1) & d.M & ~d.learned,
                    gained_vs_full=(t.y == 1) & ~d.M & d.learned,
                )
            )
            x.to_csv(dest / "paired_effects.csv")
            x.groupby("band", observed=True).sum().to_csv(dest / "by_length.csv")
            if q == "rq3":
                mask = p.isin(["L", "LM"]) & t.ok
                u = t.loc[
                    mask,
                    [
                        "coverage",
                        "overlap",
                        "size",
                        "edges",
                        "diff",
                        "local",
                        "after_local",
                    ],
                ].copy()
                u["continued"] = p[mask] == "LM"
                u["correct"] = d.learned[mask] == t.y[mask]
                u["replay_delta_vs_direct"] = d.learned_ms[mask] - d.M_ms[mask]
                u.to_csv(dest / "localization.csv")
        else:
            (dest / "INFEASIBLE.txt").write_text(
                "No eligible price on validation. Do not select on test."
            )
    for f in files:
        shutil.copy2(run / f, dest / f)
    meta = dict(
        n=len(d),
        groups=t.group.nunique(),
        positive_groups=t.loc[t.y == 1, "group"].nunique(),
        traces_sha256=digest(run / "traces.csv"),
        decisions_sha256=digest(run / "decisions_0.01.csv"),
        source=str(run),
        scope="offline estimates",
        pilot="pilot" in str(run),
    )
    (dest / "manifest.json").write_text(json.dumps(meta, indent=2))
