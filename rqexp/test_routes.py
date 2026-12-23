"""Deterministic route and fallback unit tests with no real source or external services."""

from types import SimpleNamespace
import torch
from fresh import Trial
from model import Encoder, Heads
from annotate import project


class Constant:
    def __init__(self, val):
        self.val = val

    def predict(self, frame):
        return [self.val]


def force(l, m, b):
    t.rule = SimpleNamespace(
        components=[
            ("route1", [Constant(l), Constant(m)], ["S", "n"]),
            ("route2", [Constant(b)], ["coverage", "diff"]),
        ]
    )


torch.set_num_threads(1)
torch.manual_seed(17)
t = object.__new__(Trial)
t.device = "cpu"
t.cfg = dict(radius=2, cap=64)
t.enc = Encoder("toy", "cpu")
t.net = Heads(16).eval()
t.th = {"learned": 0.5, "M": 0.5}
t.cal = {k: (1.0, 0.0) for k in ["S", "M", "L"]}
t.llm = lambda _: dict(description="Returns x.")
row = dict(id="item", code="int f(){\nint x=1;\nreturn x;\n}")
g = project(
    row["code"],
    [
        s.split()
        for s in [
            "M f.c 1 f",
            "N f.c 1 4 2 other",
            "N f.c 1 5 3 return",
            "E f.c 1 4 5 REACHING_DEF",
        ]
    ],
)
g.update(graph=2, build=1)


def run(graph):
    return t.execute([row], "learned", 1, {"item": graph})[1][0]


force(0, 0, 1)
a = run(None)
assert a["path"] == "S" and not a["request"] and not a["gen"]
force(1, 1, 1)
m = run(g)
assert m["path"] == "M" and m["gen"]
force(1, 0, 0)
l = run(g)
assert l["path"] == "L" and not l["gen"]
force(1, 0, 1)
z = run(g)
assert z["path"] == "LM" and z["prob"] == m["prob"]
t.llm = lambda _: dict(description=None)
assert run(g)["prob"] == l["prob"]
assert (
    run(dict(nodes=[], edges=[], status="timeout", build=1, graph=1))["prob"]
    == a["prob"]
)
print(
    "All four paths, tie-breaking, no early request, reuse invariance and fallbacks passed"
)
