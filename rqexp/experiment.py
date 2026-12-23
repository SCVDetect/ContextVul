"""Offline evaluation on labeled benchmark records."""

import argparse, json, random, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import roc_curve, average_precision_score, matthews_corrcoef
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from corpus import fingerprint
from timing import Clock, costs, estimate
from model import Heads, Encoder

PRICES = [0, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1]
PARTS = ["head", "cal", "late", "early", "valid", "test"]


def assign(rows, out):
    parent = {}

    def root(a):
        parent.setdefault(a, a)
        while a != parent[a]:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for r in rows:
        r["hash"] = fingerprint(r["code"])
        if r.get("commit"):
            parent[root(r["hash"])] = root("commit:" + str(r["commit"]))
    for r in rows:
        r["group"] = root(r["hash"])

    def split(groups, cuts, names):
        keys = sorted(set(groups))
        random.Random(17).shuffle(keys)
        return {
            k: names[np.searchsorted(cuts, (i + 0.5) / len(keys))]
            for i, k in enumerate(keys)
        }

    if all("pilot_partition" in r for r in rows):
        for r in rows:
            r["split"] = r["pilot_partition"]
        if len(set(r["group"] for r in rows)) != len(rows):
            raise ValueError("Pilot duplicate group")
    elif any("split" in r for r in rows):
        rank = ["train", "valid", "test"]
        best = {}
        for r in rows:
            g = r["group"]
            best[g] = max(best.get(g, 0), rank.index(r["split"]))
        for r in rows:
            if rank[best[r["group"]]] != r["split"]:
                r["split"] = "removed"
    else:
        ids = split([r["group"] for r in rows], [0.8, 0.9], ["train", "valid", "test"])
        for r in rows:
            r["split"] = ids[r["group"]]
    ids = split(
        [r["group"] for r in rows if r["split"] == "train"], [0.7, 0.8, 0.9], PARTS[:4]
    )
    for r in rows:
        if r["split"] == "train":
            r["split"] = ids[r["group"]]
    pd.DataFrame(
        [
            {k: r.get(k) for k in ["id", "hash", "commit", "group", "project", "split"]}
            for r in rows
        ]
    ).to_csv(out / "assignment.csv", index=False)
    return [r for r in rows if r["split"] != "removed"]


def scores(rows, args, out, source=None):
    prep_clock = Clock(args.device)
    enc = Encoder(args.encoder, args.device)
    net = Heads(enc.width).to(args.device)
    if source:
        net.load_state_dict(
            torch.load(source / "heads.pt", map_location=args.device, weights_only=True)
        )
    opt = torch.optim.AdamW(net.parameters(), lr=0.001)

    def feature(r):
        return enc.features(r, args.radius, args.cap)

    train = [r for r in rows if r["split"] == "head"]
    prep_clock.mark("load_and_initialization_ms")
    for epoch in range(0 if source else args.epochs):
        random.shuffle(train)
        for start in range(0, len(train), 16):
            batch = train[start : start + 16]
            opt.zero_grad()
            for r in batch:
                logits = torch.cat(list(net(feature(r)).values()))
                loss = torch.nn.functional.binary_cross_entropy_with_logits(
                    logits, torch.full_like(logits, float(r["y"])), reduction="sum"
                )
                (loss / len(batch)).backward()
            opt.step()
        prep_clock.mark(f"epoch_{epoch+1}_ms")
        print("epoch", epoch + 1, flush=True)
    torch.save(net.state_dict(), out / "heads.pt")
    net.eval()
    prep_clock.mark("checkpoint_ms")
    data = []
    with torch.no_grad():
        for r in rows:
            clock = Clock(args.device)
            x = enc.features(r, args.radius, args.cap, clock.mark)
            d = {k: r[k] for k in ["id", "y", "group", "split"]}
            d.update({k: v for k, v in x.items() if isinstance(v, (float, int))})
            d.update({k: t.item() for k, t in net(x, clock.mark).items()})
            d["sharedW"] = net.seq(x["w"]).item()
            d["cosine"] = torch.nn.functional.cosine_similarity(
                x["s"], x["w"], dim=0
            ).item()
            d.update(costs(r, clock, x))
            for key in ("graph_status", "text_status"):
                d[key] = r.get(key, "legacy")
            data.append(d)
    prep_clock.mark("complete_path_trace_ms")
    f = pd.DataFrame(data)
    measured = f.route1.isna().all()
    if measured:
        f["route1"] = f["route2"] = 0.0
    if (
        not np.isfinite(
            f[["seq", "graph", "local", "fusion", "route1", "route2", "build"]]
        )
        .all()
        .all()
        or (f[["seq", "graph", "local", "fusion", "route1", "route2", "build"]] < 0)
        .any()
        .any()
        or (f.build > f.graph).any()
    ):
        raise ValueError("Invalid timing")
    params = {}
    for key in ["L", "Mean", "Topology", "NoEdge", "CG", "M"]:
        if key not in f:
            f[key] = np.nan
    for k in ["S", "W", "L", "Mean", "Topology", "NoEdge", "CG", "M"]:
        if source:
            slope, intercept = json.loads((source / "calibration.json").read_text())[k]
            from scipy.special import expit

            f[k] = expit(f[k] * slope + intercept)
            continue
        c = f[(f.split == "cal") & f[k].notna()]
        if c.y.nunique() != 2:
            raise ValueError("Need both calibration classes with usable " + k)
        m = LogisticRegression().fit(c[[k]], c.y)
        params[k] = [float(m.coef_[0, 0]), float(m.intercept_[0])]
        ok = f[k].notna()
        f.loc[ok, k] = m.predict_proba(f.loc[ok, [k]])[:, 1]
    from scipy.special import expit

    if source:
        params = json.loads((source / "calibration.json").read_text())
    slope, bias = params["S"]
    f["sharedW"] = expit(f.sharedW * slope + bias)
    (out / "calibration.json").write_text(json.dumps(params))
    f["fusion_ok"] = f.M.notna()
    f["ok"] = f.L.notna()
    f["LM"] = f.M.fillna(f.L).fillna(f.S).where(f.ok, f.S)
    for k in ["L", "Mean", "Topology", "NoEdge", "CG", "M"]:
        f[k] = f[k].fillna(f.S)
    f["entropy"] = -sum(p * np.log(p.clip(lower=1e-12)) for p in (f.S, 1 - f.S))
    f["diff"] = abs(f.S - f.L)
    f["random"] = np.random.default_rng(args.seed).random(len(f))
    if measured:
        if source:
            pilot = json.loads((source / "router_ms.json").read_text())
        else:
            a, b = [f[f.split == k] for k in ("late", "early")]
            if a.empty or b.empty or not a.ok.any():
                raise ValueError(
                    "Insufficient independent policy groups with valid slices"
                )
            pilot = estimate(
                fit(
                    a,
                    b,
                    "learned",
                    0.01,
                    np.median(pd.concat([a, b]).eval("seq+graph+fusion")),
                ),
                a[a.ok],
            )
        for key, value in pilot.items():
            f[key] = value
        (out / "router_ms.json").write_text(json.dumps(pilot))
    prep_clock.mark("calibration_and_router_pilot_ms")
    (out / "offline_costs.json").write_text(json.dumps(prep_clock.parts, indent=2))
    return f


def fit(a, b, mode, price, scale):
    first = ["S", "entropy"] + ([] if mode == "noLength" else ["n", "r", "lines"])
    second = first + ["size", "edges", "coverage", "overlap", "diff"]

    def regress(x, y):
        m = (
            make_pipeline(StandardScaler(), Ridge())
            if mode == "linear"
            else (
                GradientBoostingRegressor(n_estimators=40, max_depth=2, random_state=17)
            )
        )
        return m.fit(x, y)

    def loss(f, k):
        return (f.y - f[k]) ** 2

    def gain(f):
        return (
            loss(f, "L")
            - loss(f, "LM")
            - price / scale * (f.after_local + (f.build if mode == "double" else 0))
        )

    a = a[a.ok]
    late = regress(a[second], gain(a))

    def go(f):
        return f.ok & (late.predict(f[second]) > 0)

    sl = (
        loss(b, "S")
        - loss(b, "L")
        - price / scale * (b.graph + b.local + b.ok * b.route2)
    )
    if mode != "greedy":
        sl += go(b) * gain(b)
    sm = loss(b, "S") - loss(b, "M") - price / scale * (b.graph + b.fusion)
    left, right = regress(b[first], sl), regress(b[first], sm)

    def decide(f):
        l, m = left.predict(f[first]), right.predict(f[first])
        if mode == "binary":
            l[:] = -np.inf
        if mode == "cascade":
            m[:] = -np.inf
        return np.select(
            [(m > 0) & (m >= l), l > 0], ["M", np.where(go(f), "LM", "L")], "S"
        )

    decide.components = [("route1", [left, right], first), ("route2", [late], second)]
    return decide


def replay(f, path, routed=True):
    path = np.broadcast_to(path, (len(f),))
    loc = np.isin(path, ["L", "LM"])
    p = np.select([path == k for k in ["M", "LM", "L"]], [f.M, f.LM, f.L], f.S)
    t = (
        f.seq
        + (path != "S") * f.graph
        + loc * f.local
        + (path == "M") * f.fusion
        + (path == "LM") * f.after_local
    )
    if routed:
        t = t + f.route1 + loc * f.ok * f.route2
    return p, t.to_numpy(), path


def threshold(y, p, ceiling):
    if len(set(y)) != 2:
        raise ValueError("Validation needs both classes")
    fp, tp, th = roc_curve(y, p, drop_intermediate=False)
    i = np.argmax(np.where(fp <= ceiling, tp, -1))
    return th[i], tp[i], fp[i]


def metrics(y, p, z):
    pos = y == 1
    return dict(
        n=len(y),
        positive=int(pos.sum()),
        recall=z[pos].mean(),
        fpr=z[~pos].mean(),
        precision=y[z].mean() if z.any() else np.nan,
        F1=2 * int((z & pos).sum()) / max(1, int(z.sum() + pos.sum())),
        AP=average_precision_score(y, p),
        MCC=matthews_corrcoef(y, z),
        warnings1000=1000 * z.mean(),
    )


def study(f, out):
    head, _, a, b, v, t = [f[f.split == k].copy() for k in PARTS]
    scale = np.median(pd.concat([a, b]).eval("seq+graph+fusion"))
    if scale <= 0:
        raise ValueError("Positive direct times required")
    (out / "scale.txt").write_text(str(scale))
    routing_start = time.perf_counter()
    candidates = {}
    for k in ["M", "S", "L", "CG", "W", "Topology", "Mean", "NoEdge"]:

        def fixed(x, k=k):
            if k in ["S", "L", "M"]:
                return replay(x, k, False)
            return (
                x[k].to_numpy(),
                (
                    x["cost_" + k].to_numpy()
                    if "cost_" + k in x
                    else np.full(len(x), np.nan)
                ),
                np.repeat(k, len(x)),
            )

        candidates[k] = [(0, fixed)]
    for dest in ["L", "M"]:
        candidates["overflow" + dest] = [
            (510, lambda x, d=dest: replay(x, np.where(x.n > 510, d, "S")))
        ]
    for mode in [
        "learned",
        "linear",
        "binary",
        "cascade",
        "greedy",
        "double",
        "noLength",
    ]:
        candidates[mode] = [
            (price, lambda x, rule=fit(a, b, mode, price, scale): replay(x, rule(x)))
            for price in PRICES
        ]
    offline = json.loads((out / "offline_costs.json").read_text())
    offline["fit_all_router_variants_ms"] = (time.perf_counter() - routing_start) * 1000
    (out / "offline_costs.json").write_text(json.dumps(offline, indent=2))
    summary, grid, lengths, changes = [], [], [], []
    for ceiling in [0.01, 0.005, 0.02]:
        if ceiling == 0.005 and (v.y == 0).sum() < 200:
            continue
        choices = {}

        def evaluate(name, options, budget=None):
            trials = []
            for price, rule in options:
                p, c, _ = rule(v)
                th, rec, fp = threshold(v.y, p, ceiling)
                cost = c.mean()
                grid.append(
                    dict(
                        method=name,
                        ceiling=ceiling,
                        parameter=price,
                        threshold=th,
                        recall=rec,
                        fpr=fp,
                        ms=cost,
                    )
                )
                trials.append((cost, rec, price, th, rule))
            if budget is not None:
                pick = min(trials, key=lambda r: abs(r[0] - budget))
            elif len(options) > 1:
                eligible = [r for r in trials if r[1] >= choices["M"][1] - 0.02]
                if not eligible:
                    summary.append(
                        dict(method=name, ceiling=ceiling, status="infeasible")
                    )
                    return
                pick = min(eligible, key=lambda r: r[0])
            else:
                pick = trials[0]
            choices[name] = pick

        for name, options in candidates.items():
            evaluate(name, options)
        for key in ["entropy", "random", "n"]:
            options = [
                (q, lambda x, q=q, key=key: replay(x, np.where(x[key] > q, "M", "S")))
                for q in np.unique(
                    np.r_[-1, np.quantile(v[key], np.linspace(0, 1, 101))]
                )
            ]
            if key == "n":
                evaluate("tunedLength", options)
            if "learned" in choices:
                evaluate("matched_" + key, options, choices["learned"][0])
        pred = t[["id", "group", "n", "r", "size", "coverage"]].copy()
        for name, (cost, rec, price, th, rule) in choices.items():
            p, c, path = rule(t)
            pred[name + "_p"], pred[name + "_ms"], pred[name + "_path"], pred[name] = (
                p,
                c,
                path,
                p >= th,
            )
        pred["sharedW"] = t.sharedW >= choices["S"][3]
        pred["sharedW_p"] = t.sharedW
        pred.to_csv(out / f"decisions_{ceiling}.csv", index=False)
        y = t.y.to_numpy()
        for name, (cost, rec, price, th, _) in choices.items():
            z, p, c, path = [
                pred[name + k].to_numpy() for k in ["", "_p", "_ms", "_path"]
            ]
            summary.append(
                dict(
                    method=name,
                    ceiling=ceiling,
                    status="selected",
                    parameter=price,
                    threshold=th,
                    val_ms=cost,
                    val_recall=rec,
                    replay_ms=c.mean(),
                    **metrics(y, p, z),
                )
            )
            if ceiling != 0.01:
                continue
            for i, mask in enumerate(
                np.digitize(t.n, [255, 510, 1020], right=True) == j for j in range(4)
            ):
                if mask.any():
                    early = mask & (path == "S")
                    pos = mask & (y == 1)
                    lengths.append(
                        dict(
                            method=name,
                            bin=i + 1,
                            n=mask.sum(),
                            positive=pos.sum(),
                            stop=early.sum() / mask.sum(),
                            early_FN=(early & ~z & (y == 1)).sum(),
                            recall=z[pos].mean() if pos.any() else np.nan,
                            extra_ms=(c - t.seq.to_numpy())[mask].sum(),
                            error_delta=((z != y) & mask).sum()
                            - ((pred.S.to_numpy() != y) & mask).sum(),
                        )
                    )
        if ceiling == 0.01:
            t["y"].to_frame().assign(id=t.id).to_csv(out / "labels.csv", index=False)
            t["LM_decision"] = t.LM >= choices["M"][3]
            t.loc[~t.ok, "LM_decision"] = pred.L
            for key in ["r", "size", "coverage"]:
                cuts = np.unique(head[key].quantile([0.25, 0.5, 0.75]))
                bins = np.searchsorted(cuts, t[key])
                for i in np.unique(bins):
                    for label in [0, 1]:
                        mask = (bins == i) & (y == label)
                        for src, dst in [
                            ("S", "sharedW"),
                            ("S", "W"),
                            ("W", "L"),
                            ("NoEdge", "L"),
                            ("CG", "M"),
                            ("S", "L"),
                            ("S", "M"),
                            ("L", "LM"),
                        ]:
                            u = pred[src].to_numpy()
                            w = (
                                t.LM_decision.to_numpy()
                                if dst == "LM"
                                else pred[dst].to_numpy()
                            )
                            changes.append(
                                dict(
                                    feature=key,
                                    cuts=list(cuts),
                                    bin=i,
                                    label=label,
                                    transition=src + "->" + dst,
                                    n=mask.sum(),
                                    corrected=(
                                        mask & (u != label) & (w == label)
                                    ).sum(),
                                    introduced=(
                                        mask & (u == label) & (w != label)
                                    ).sum(),
                                )
                            )
            oracle = np.minimum.reduce(
                [
                    np.where(pred[k] == pred.M, pred[k + "_ms"], np.inf)
                    for k in ["S", "L", "M"]
                ]
            )
            audit = t[
                [
                    "id",
                    "seq",
                    "graph",
                    "build",
                    "local",
                    "fusion",
                    "route1",
                    "route2",
                    "ok",
                ]
            ].copy()
            audit["oracle_ms"] = oracle
            audit.to_csv(out / "rq1_cost.csv", index=False)
    for name, data in [
        ("validation", grid),
        ("rq2_rq3", summary),
        ("length", lengths),
        ("rq1_changes", changes),
    ]:
        pd.DataFrame(data).to_csv(out / (name + ".csv"), index=False)


def toy():
    for i in range(240):
        code = f"int f{i}() {{ int x = {i%7}; return x; }}"
        k = code.index("return")
        yield dict(
            id=str(i),
            code=code,
            y=i % 2,
            commit=str(i),
            nodes=[[0, k, "other"], [k, len(code), "return"]],
            edges=[[0, 1, "data"]],
            description="Returns an integer.",
            ms=dict(
                seq=1, graph=3, local=1, fusion=8, route1=0.01, route2=0.01, build=2
            ),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data")
    parser.add_argument("--encoder")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--radius", type=int, default=2)
    parser.add_argument("--cap", type=int, default=64)
    args = parser.parse_args()
    if args.data and (not args.encoder or args.encoder == "toy"):
        parser.error("Supply a local CodeBERT snapshot with --encoder")
    args.encoder = args.encoder or "toy"
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)

    rows = (
        [json.loads(s) for s in Path(args.data).open(encoding="utf8") if s.strip()]
        if args.data
        else list(toy())
    )
    if len(set(r["id"] for r in rows)) != len(rows) or any(
        r["y"] not in (0, 1) for r in rows
    ):
        raise ValueError("Unique ids and binary labels required")
    if any(
        not {"nodes", "edges", "description"} <= r.keys()
        or not ({"ms", "timing_inputs"} & r.keys())
        for r in rows
    ):
        parser.error(
            "Incomplete benchmark. Run assemble.py with measured annotations first."
        )
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "config.json").write_text(json.dumps(vars(args), default=str))
    rows = assign(rows, args.out)
    f = scores(rows, args, args.out)
    f.to_csv(args.out / "traces.csv", index=False)
    timing_cols = [
        k
        for k in f
        if k.startswith("op_")
        or k
        in "id split graph_status text_status generation seq graph build local fusion after_local route1 route2".split()
    ]
    f[timing_cols].to_csv(args.out / "timing.csv", index=False)
    f.loc[
        f.split == "test",
        ["id", "group", "S", "L", "M", "LM", "CG", "W", "ok", "fusion_ok"],
    ].to_csv(args.out / "scores.csv", index=False)
    study(f, args.out)
    print("Benchmark replay complete", args.out)
