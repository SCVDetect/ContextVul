"""Paired clocks for held-out rows of the fixed labeled benchmark only."""

from pathlib import Path
from itertools import islice
import json, time, platform, random, hashlib
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from scipy.special import expit
from experiment import fit, metrics
from model import Encoder, Heads
from prepare import rows, digest
from annotate import extract, valid, sha
from describe import Description


def now():
    return time.perf_counter_ns() / 1e6


def infer_router(component, features):
    name, models, columns = component
    frame = pd.DataFrame([features], columns=columns)
    return [model.predict(frame)[0] for model in models]


class Trial:
    def __init__(self, run, dataset, dest, device):
        self.dest = dest
        self.cli = Path("tools/joern-4.0.718/joern").resolve()
        self.device = device
        self.cfg = json.loads((run / "config.json").read_text())
        self.seed = self.cfg["seed"]
        self.cal = json.loads((run / "calibration.json").read_text())
        self.enc = Encoder(self.cfg["encoder"], device)
        self.net = Heads(self.enc.width).to(device).eval()
        self.net.load_state_dict(
            torch.load(run / "heads.pt", weights_only=True, map_location=device)
        )
        meta = json.loads((run / "annotation_config.json").read_text())["config"]
        self.timeout = meta["timeout"]
        self.llm = Description(
            meta["model"], meta["revision"], device, quick=dataset == "pilot"
        )
        select = pd.read_csv(run / "rq2_rq3.csv", float_precision="round_trip")
        lock = select[select.ceiling == 0.01].set_index("method")
        self.th = lock.threshold.to_dict()
        self.rule = None
        tr = pd.read_csv(run / "traces.csv", float_precision="round_trip")
        if lock.loc["learned", "status"] == "selected":
            self.rule = fit(
                tr[tr.split == "late"],
                tr[tr.split == "early"],
                "learned",
                lock.loc["learned", "parameter"],
                float((run / "scale.txt").read_text()),
            )
        self.test = tr.loc[tr.split == "test", ["id", "group", "y"]].copy()
        self.decisions = pd.read_csv(run / "decisions_0.01.csv").set_index("id")
        self.groups = {}
        for i, k in zip(self.test.id, self.test.group):
            self.groups[i] = k
        self.warm = tr.loc[tr.split == "head", "id"].iloc[0]
        self.data = []
        folder = Path("data/processed") / dataset
        path = folder / "corpus.jsonl"
        if (
            digest(path)
            != json.loads((folder / "manifest.json").read_text())["corpus_sha256"]
        ):
            raise ValueError("Corpus has changed")
        for r in rows(path):
            if r["id"] == self.warm:
                self.primer = r
            if r["id"] in self.groups:
                if r.get("pilot_partition", r["split"]) != "test":
                    raise ValueError("Wrong split")
                self.data.append(r)
        if [r["id"] for r in self.data] != list(self.test.id) or [
            r["y"] for r in self.data
        ] != list(self.test.y):
            raise ValueError("Holdout mismatch")
        self.order = sha(list(self.test.id))
        self.seed = int(self.seed)
        torch.set_num_threads(4 if device == "cpu" else 1)

    def sync(self):
        if self.device.startswith("cuda"):
            torch.cuda.synchronize(self.device)

    def score(self, k, v):
        a, b = self.cal[k]
        return float(expit(v.item() * a + b))

    @torch.inference_mode()
    def execute(self, records, method, batch, warm_graphs=None):
        self.sync()
        start = now()
        items = []

        def selected():
            for r in records:
                base = self.enc.bounded(r)
                p = self.score("S", self.net.seq(base[4]))
                n = len(base[0])
                feat = dict(
                    S=p,
                    n=n,
                    r=max(0, n - 510) / n,
                    lines=len(r["code"].splitlines()),
                    entropy=-p * np.log(max(1e-12, p))
                    - (1 - p) * np.log(max(1e-12, 1 - p)),
                )
                tick = now()
                action = method
                if method == "learned":
                    l, m = infer_router(self.rule.components[0], feat)
                    action = "M" if m > 0 and m >= l else ("L" if l > 0 else "S")
                elif method == "overflowM":
                    action = "M" if n > 510 else "S"
                row = dict(
                    id=r["id"],
                    path=action,
                    prob=p,
                    request=action != "S",
                    gen=False,
                    failure="",
                    router_ms=now() - tick if method != "M" else 0,
                    graph_digest="",
                )
                items.append(row)
                if action != "S":
                    yield (r, base, feat, row)

        pending = selected()
        units = 0
        while block := list(islice(pending, batch)):
            if warm_graphs is None:
                gs = extract(
                    [z[0] for z in block],
                    self.cli,
                    self.timeout,
                    self.dest / "joern.log",
                )
                units += 1
            else:
                gs = [warm_graphs[z[0]["id"]] for z in block]
            for (record, base, feat, row), g in zip(block, gs):
                if not valid(g, record["code"]):
                    raise ValueError("Malformed PDG")
                row["graph_digest"] = sha([g["nodes"], g["edges"]])
                if not g["nodes"]:
                    row["failure"] = g["status"]
                    continue
                local = row["path"] == "L"
                x = self.enc.features(
                    dict(code=record["code"], nodes=g["nodes"], edges=g["edges"]),
                    self.cfg["radius"],
                    self.cfg["cap"],
                    base=base,
                    localize=local,
                    controls=False,
                )
                if local:
                    if not x["groups"]:
                        row["failure"] = "no_anchor"
                        continue
                    z = self.net.local["L"](x["g"], x["rel"])
                    v = torch.stack([z[list(h)].mean(0) for h in x["groups"]]).amax(0)
                    pl = self.score("L", self.net.read["L"](torch.cat([x["s"], v])))
                    row["prob"] = pl
                    feat.update(
                        {k: x[k] for k in ("size", "edges", "coverage", "overlap")}
                    )
                    feat["diff"] = abs(feat["S"] - pl)
                    tick = now()
                    go = infer_router(self.rule.components[1], feat)[0] > 0
                    row["router_ms"] += now() - tick
                    if not go:
                        continue
                    row["path"] = "LM"
                row["gen"] = True
                try:
                    desc = self.llm(record["code"])["description"]
                except (RuntimeError, ValueError) as err:
                    row["failure"] = "description_" + type(err).__name__
                    continue
                if not desc:
                    row["failure"] = "description_empty"
                    continue
                text = self.enc.window(self.enc.tokenize(desc)[0][:510])[0]
                z = self.net.graph(x["g"], x["rel"]).mean(0)
                v = torch.cat(
                    [
                        F.normalize(layer(t), dim=0)
                        for layer, t in zip(self.net.proj, [x["s"], z, text])
                    ]
                )
                row["prob"] = self.score("M", self.net.fuse["M"](v))
        for row in items:
            row["alert"] = row["prob"] >= self.th[method]
        self.sync()
        return now() - start, items, units


def paired(run, dataset, dest, device, batches, repeats, regimes):
    dest.mkdir(parents=True, exist_ok=True)
    t0 = now()
    t = Trial(run, dataset, dest, device)
    t.sync()
    env = dict(
        device=device,
        hardware=(
            torch.cuda.get_device_name(device)
            if device.startswith("cuda")
            else platform.processor()
        ),
        python=platform.python_version(),
        torch=torch.__version__,
        platform=platform.platform(),
        load_ms=now() - t0,
        order=t.order,
        seed=t.seed,
        repeats=repeats,
        joern="4.0.718",
    )
    (dest / "environment.json").write_text(json.dumps(env, indent=2))
    t.execute([t.primer], "M", 1)
    methods = ["M", "overflowM"]
    if t.rule:
        methods.append("learned")
    else:
        (dest / "INFEASIBLE.txt").write_text(
            "No validation-eligible learned price. No learned speedup claim."
        )
    rng = random.Random(t.seed)
    clocks = []
    comparisons = []
    for batch in batches:
        for regime in regimes:
            graphs = None
            setup = 0
            if regime == "warm":
                graphs = {}
                tick = now()
                for j in range(0, len(t.data), batch):
                    subset = t.data[j : j + batch]
                    graphs.update(
                        zip(
                            [r["id"] for r in subset],
                            extract(subset, t.cli, t.timeout, dest / "warm.log"),
                        )
                    )
                setup = now() - tick
            for rep in range(repeats):
                order = methods.copy()
                rng.shuffle(order)
                pair = {}
                for position, method in enumerate(order):
                    if device.startswith("cuda"):
                        torch.cuda.reset_peak_memory_stats(device)
                    cpu = time.process_time()
                    elapsed, items, units = t.execute(t.data, method, batch, graphs)
                    cpu = (time.process_time() - cpu) * 1000
                    frame = pd.DataFrame(items)
                    frame["group"] = t.test.group.to_numpy()
                    frame.to_csv(
                        dest / f"{regime}_{batch}_{rep}_{method}.csv", index=False
                    )
                    expected = t.decisions.loc[frame.id, method].to_numpy()
                    ms = t.decisions.loc[frame.id, method + "_ms"].sum()
                    entry = dict(
                        seed=t.seed,
                        repeat=rep,
                        position=position,
                        batch=batch,
                        regime=regime,
                        order=t.order,
                        method=method,
                        wall_ms=elapsed,
                        cpu_process_ms=cpu,
                        peak_cuda_bytes=(
                            torch.cuda.max_memory_allocated(device)
                            if device.startswith("cuda")
                            else None
                        ),
                        throughput=len(items) * 1000 / elapsed,
                        requests=int(frame.request.sum()),
                        build_units=units,
                        generations=int(frame.gen.sum()),
                        failures=int((frame.failure != "").sum()),
                        router_ms=frame.router_ms.sum(),
                        replay_ms=ms,
                        alert_mismatches=int(
                            (expected != frame.alert.to_numpy()).sum()
                        ),
                        cache_setup_ms=setup,
                        **metrics(
                            t.test.y.to_numpy(),
                            frame.prob.to_numpy(),
                            frame.alert.to_numpy(),
                        ),
                    )
                    clocks.append(entry)
                    pair[method] = (entry, frame)
                    pd.DataFrame(clocks).to_csv(dest / "clocks.csv", index=False)
                    print(
                        regime, batch, rep, method, round(elapsed, 2), "ms", flush=True
                    )
                base, full = pair["M"]
                for method, (e, frame) in pair.items():
                    if method == "M":
                        continue
                    mismatch = (
                        frame.request & (frame.graph_digest != full.graph_digest)
                    ).sum()
                    comparisons.append(
                        dict(
                            seed=t.seed,
                            repeat=rep,
                            batch=batch,
                            regime=regime,
                            method=method,
                            saved_ms=base["wall_ms"] - e["wall_ms"],
                            saved_pct=100 * (1 - e["wall_ms"] / base["wall_ms"]),
                            time_ratio=e["wall_ms"] / base["wall_ms"],
                            replay_ratio=e["replay_ms"] / base["replay_ms"],
                            avoided_requests=len(frame) - e["requests"],
                            avoided_generations=base["generations"] - e["generations"],
                            recall_delta=e["recall"] - base["recall"],
                            fpr=e["fpr"],
                            direct_fpr=base["fpr"],
                            graph_mismatches=mismatch,
                        )
                    )
                pd.DataFrame(comparisons).to_csv(dest / "paired.csv", index=False)
    (dest / "COMPLETE").write_text(t.order)
