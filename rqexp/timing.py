"""Synchronized offline component timings, milliseconds."""

import time, torch, numpy as np
from collections import Counter


class Clock:
    def __init__(self, device):
        self.device = device
        self.parts = Counter()
        self.mark(None)

    def mark(self, key):
        if str(self.device).startswith("cuda"):
            torch.cuda.synchronize(self.device)
        now = time.perf_counter_ns()
        if key:
            self.parts[key] += (now - self.last) / 1e6
        self.last = now


def costs(r, clock, x):
    if "timing_inputs" not in r:
        return dict(r["ms"], after_local=r["ms"]["fusion"])
    old = r["timing_inputs"]
    m = clock.parts
    shared = (m["windows"] + m["relation"] + m["align"]) if x["g"] is not None else 0
    local = m["slice"] + m["head_L"] + (shared if x["groups"] else 0)
    fusion = (
        old["generation"] + m["text"] + m["graph_head"] + m["head_M"]
        if x["text"] is not None
        else old["generation"]
    )
    direct = fusion + shared if x["g"] is not None else 0
    seq = m["tokenize"] + m["bounded"] + m["head_S"]
    control = dict(
        cost_W=m["tokenize"]
        + (m["windows"] if x["n"] > 510 else m["bounded"])
        + m["pool"]
        + m["head_W"],
        cost_CG=seq + old["graph"] + shared + m["graph_head"] + m["head_CG"],
    )
    for k in ["NoEdge", "Mean", "Topology"]:
        extra = (
            (m["relation"] + m["topology"] if k == "Topology" else shared)
            if x["groups"]
            else 0
        )
        control["cost_" + k] = seq + old["graph"] + m["slice"] + extra + m["head_" + k]
    return dict(
        old,
        **control,
        **{"op_" + k: v for k, v in m.items()},
        seq=seq,
        local=local if x["g"] is not None else 0,
        fusion=direct,
        after_local=fusion if x["g"] is not None else 0,
        route1=np.nan,
        route2=np.nan
    )


def estimate(rule, frame):
    """Measure resident one-row predictions for a representative training policy."""
    result = {}
    for name, models, cols in rule.components:
        x = frame[cols].iloc[:128]
        if x.empty:
            raise ValueError("No router pilot rows")
        times = []
        for i in range(len(x) + 3):
            row = x.iloc[[i % len(x)]]
            start = time.perf_counter_ns()
            for model in models:
                model.predict(row)
            if i >= 3:
                times.append((time.perf_counter_ns() - start) / 1e6)
        result[name] = float(np.median(times))
    return result
