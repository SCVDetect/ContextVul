"""Frozen feature extraction and supervised benchmark heads."""

import torch
from torch import nn
from torch.nn import functional as F
from collections import deque


def slices(nodes, edges, radius=2, cap=64):
    adj = [set() for _ in nodes]
    for i, j, _ in edges:
        adj[i].add(j)
        adj[j].add(i)
    result = set()
    for i, node in enumerate(nodes):
        if node[2] not in ("call", "return"):
            continue
        seen = {i}
        queue = deque([(i, 0)])
        while queue and len(seen) < cap:
            v, d = queue.popleft()
            if d >= radius:
                continue
            for w in sorted(adj[v] - seen, key=lambda k: (nodes[k][0], k)):
                seen.add(w)
                queue.append((w, d + 1))
                if len(seen) == cap:
                    break
        result.add(tuple(sorted(seen)))
    return sorted(result)


class Encoder:
    def __init__(self, path, device):
        self.device = device
        self.width = 16
        self.tiny = path == "toy"
        if not self.tiny:
            from transformers import AutoModel, AutoTokenizer

            self.tok = AutoTokenizer.from_pretrained(
                path, use_fast=True, local_files_only=True
            )
            self.net = (
                AutoModel.from_pretrained(path, local_files_only=True).eval().to(device)
            )
            self.net.requires_grad_(False)
            self.width = self.net.config.hidden_size
            assert self.tok.num_special_tokens_to_add(False) == 2

    def tokenize(self, src):
        if self.tiny:
            return list(map(ord, src)), [(i, i + 1) for i in range(len(src))]
        x = self.tok(
            src, add_special_tokens=False, return_offsets_mapping=True, verbose=False
        )
        return x.input_ids, x.offset_mapping

    @torch.no_grad()
    def window(self, ids):
        if self.tiny:
            x = torch.sin(
                torch.tensor(ids, device=self.device)[:, None]
                * torch.arange(1, 17, device=self.device)
                * 0.013
            )
            return x.mean(0), x
        inp = torch.tensor(
            [self.tok.build_inputs_with_special_tokens(ids)], device=self.device
        )
        h = self.net(input_ids=inp).last_hidden_state[0]
        return h[0], h[1:-1]

    def bounded(self, row, mark=lambda k: None):
        ids, offset = self.tokenize(row["code"])
        n = len(ids)
        if not n:
            raise ValueError("Empty code")
        idx = list(range(n))
        keep = idx if n <= 510 else idx[:255] + idx[-255:]
        mark("tokenize")
        _, head = self.window([ids[i] for i in keep])
        s = head.mean(0)
        mark("bounded")
        return ids, offset, idx, keep, s, head

    def features(
        self,
        row,
        radius,
        cap,
        mark=lambda k: None,
        base=None,
        localize=True,
        controls=True,
    ):
        ids, offset, idx, keep, s, head = (
            base if base is not None else self.bounded(row, mark)
        )
        n = len(ids)
        windows = (
            [(s, head)]
            if n <= 510
            else [self.window(ids[i : i + 510]) for i in range(0, n, 510)]
        )
        mark("windows")
        full = torch.cat([x for _, x in windows])
        multi = full.mean(0) if controls else None
        mark("pool")
        nodes = row.get("nodes") or []
        edges = row.get("edges", [])
        for a, b, _ in nodes:
            if not 0 <= a < b <= len(row["code"]):
                raise ValueError(row["id"])
        rel = [[] for _ in range(4)]
        for i, j, t in edges:
            if not 0 <= min(i, j) <= max(i, j) < len(nodes):
                raise ValueError(row["id"])
            k = {"control": 0, "data": 2}[t]
            rel[k].append((i, j))
            rel[k + 1].append((j, i))
        mark("relation")
        groups = slices(nodes, edges, radius, cap) if localize else []
        covered = set().union(*groups)
        mark("slice")
        desc = row.get("description")
        text = self.window(self.tokenize(desc)[0][:510])[0] if desc and nodes else None

        mark("text")

        def align(h, indices):
            mapping = [[] for _ in nodes]
            for j, i in enumerate(indices):
                l, r = offset[i]
                for k, (a, b, _) in enumerate(nodes):
                    if l < b and r > a and r > l:
                        mapping[k].append(j)
            return torch.stack(
                [h[m].mean(0) if m else torch.zeros_like(s) for m in mapping]
            ), torch.tensor([not m for m in mapping], device=h.device)

        g = align(full, idx) if nodes else None
        rel_t = [
            torch.tensor(p, device=s.device, dtype=torch.long).reshape(-1, 2).T
            for p in rel
        ]
        mark("align")
        topo = align(head, keep) if nodes and controls else None
        mark("topology")
        return dict(
            s=s,
            w=multi,
            text=text,
            g=g,
            topo=topo,
            groups=groups,
            rel=rel_t,
            n=n,
            r=max(0, n - 510) / n,
            lines=len(row["code"].splitlines()),
            size=len(nodes),
            edges=len(edges),
            coverage=len(covered) / max(1, len(nodes)),
            overlap=1 - len(covered) / max(1, sum(map(len, groups))) if groups else 0,
        )


class Graph(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.missing = nn.Parameter(torch.zeros(d))
        self.start = nn.Linear(d, h)
        self.layers = nn.ModuleList(nn.Linear(5 * h, h) for _ in range(2))

    def forward(self, pair, relations):
        x, missing = pair
        h = F.relu(self.start(torch.where(missing[:, None], self.missing, x)))
        for layer in self.layers:
            parts = [h]
            for src, dst in relations:
                agg = torch.zeros_like(h).index_add_(0, dst, h[src])
                count = h.new_zeros(len(h)).index_add_(0, dst, h.new_ones(len(dst)))
                parts.append(agg / count.clamp_min(1)[:, None])
            h = F.relu(layer(torch.cat(parts, 1)))
        return h


class Heads(nn.Module):
    def __init__(self, d, h=64):
        super().__init__()
        self.seq = nn.Linear(d, 1)
        self.multi = nn.Linear(d, 1)
        self.local = nn.ModuleDict(
            {k: Graph(d, h) for k in ["L", "Mean", "Topology", "NoEdge"]}
        )
        self.read = nn.ModuleDict({k: nn.Linear(d + h, 1) for k in self.local})
        self.graph = Graph(d, h)
        self.proj = nn.ModuleList(nn.Linear(i, h) for i in [d, h, d])
        self.fuse = nn.ModuleDict(
            {
                k: nn.Sequential(nn.Linear(i * h, h), nn.ReLU(), nn.Linear(h, 1))
                for k, i in [("CG", 2), ("M", 3)]
            }
        )

    def forward(self, x, mark=lambda k: None):
        s = x["s"]
        mark(None)
        out = dict(S=self.seq(s))
        mark("head_S")
        out["W"] = self.multi(x["w"])
        mark("head_W")
        if x["g"] is None:
            return out
        if x["groups"]:
            for k, net in self.local.items():
                rel = x["rel"]
                if k == "NoEdge":
                    rel = [r[:, :0] for r in rel]
                z = net(x["topo" if k == "Topology" else "g"], rel)
                v = torch.stack([z[list(g)].mean(0) for g in x["groups"]])
                pooled = v.mean(0) if k == "Mean" else v.amax(0)
                out[k] = self.read[k](torch.cat([s, pooled]))
                mark("head_" + k)
        z = self.graph(x["g"], x["rel"]).mean(0)
        mark("graph_head")
        for k, m in self.fuse.items():
            inputs = [s, z] if k == "CG" else [s, z, x["text"]]
            if inputs[-1] is not None:
                out[k] = m(
                    torch.cat(
                        [F.normalize(p(v), dim=0) for p, v in zip(self.proj, inputs)]
                    )
                )
                mark("head_" + k)
        return out
