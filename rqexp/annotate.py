"""Offline representation preparation for the three pinned, labeled corpora."""

import argparse, hashlib, json, os, signal, subprocess, tempfile, math, time
from pathlib import Path
from itertools import islice
from collections import Counter, defaultdict
from prepare import rows, digest, SOURCES
from assemble import assemble
from describe import DEFAULT, REV, PROMPT, Description

SC = Path(__file__).with_name("lines.sc").resolve()


def sha(x):
    return hashlib.sha256(
        json.dumps(x, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def store(path, key, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(dict(key=key, data=value, checksum=sha([key, value]))))
    tmp.replace(path)


def load(path, key):
    try:
        x = json.loads(path.read_text())
        if x["key"] == key and x["checksum"] == sha([key, x["data"]]):
            return x["data"]
    except (OSError, ValueError, TypeError, KeyError):
        pass
    return None


def project(code, items):
    methods = [m for m in items if m[0] == "M" and m[3] not in ("<global>", "<init>")]
    if len(methods) != 1:
        return dict(
            nodes=[], edges=[], status="multiple_methods" if methods else "no_method"
        )
    mid = methods[0][2]
    spans = {}
    pos = 0
    for i, line in enumerate(code.split("\n"), 1):
        if line.strip():
            spans[i] = (pos, pos + len(line))
        pos += len(line) + 1
    nums = {}
    kinds = {}
    for v in items:
        if v[2] != mid or v[0] != "N":
            continue
        n = int(v[4])
        if n not in spans:
            continue
        nums[v[3]] = n
        kinds[n] = max(
            kinds.get(n, "other"), v[5], key=["other", "call", "return"].index
        )
    lines = sorted(kinds)
    ix = {n: i for i, n in enumerate(lines)}
    edges = set()
    for v in items:
        if v[2] != mid or v[0] != "E":
            continue
        i, j = nums.get(v[3]), nums.get(v[4])
        if i and j and i != j:
            edges.add((ix[i], ix[j], {"CDG": "control", "REACHING_DEF": "data"}[v[5]]))
    if len(lines) < 2 or not edges:
        return dict(
            nodes=[],
            edges=[],
            status="too_few_lines" if len(lines) < 2 else "no_cross_line_dependency",
        )
    return dict(
        nodes=[[*spans[n], kinds[n]] for n in lines],
        lines=lines,
        edges=[list(e) for e in sorted(edges)],
        status="ok",
    )


def valid(g, code):
    try:
        if not (math.isfinite(g["graph"]) and g["graph"] >= g["build"] > 0):
            return False
        if g["status"] != "ok":
            return (
                g["status"]
                in (
                    "multiple_methods",
                    "no_method",
                    "too_few_lines",
                    "no_cross_line_dependency",
                    "timeout",
                )
                and g["nodes"] == g["edges"] == []
            )
        nodes = g["nodes"]
        if (
            len(nodes) < 2
            or not g["edges"]
            or len(nodes) != len(g["lines"])
            or g["lines"] != sorted(set(g["lines"]))
        ):
            return False
        for (i, j, t), line in zip(nodes, g["lines"]):
            if not (
                0 <= i < j <= len(code)
                and t in ("call", "return", "other")
                and code[i:j].strip()
                and code.count("\n", 0, i) + 1 == line
                and (not i or code[i - 1] == "\n")
                and "\n" not in code[i:j]
                and (j == len(code) or code[j] == "\n")
            ):
                return False
        return all(
            0 <= min(i, j) <= max(i, j) < len(nodes)
            and i != j
            and t in ("data", "control")
            for i, j, t in g["edges"]
        )
    except (KeyError, TypeError, ValueError):
        return False


def extract(batch, cli, timeout, log):
    with tempfile.TemporaryDirectory() as d:
        start = time.perf_counter()
        src = Path(d) / "src"
        src.mkdir()
        target = Path(d) / "out"
        for i, r in enumerate(batch):
            (src / f"{i}.c").write_text(r["code"], encoding="utf8")
        with log.open("w") as stream:
            proc = subprocess.Popen(
                [
                    str(cli),
                    "--script",
                    str(SC),
                    "--param",
                    f"src={src}",
                    "--param",
                    f"dest={target}",
                ],
                cwd=d,
                stdout=stream,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                rc = proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
                return [
                    dict(status="timeout", nodes=[], edges=[], build=ms, graph=ms)
                    for ms in [(time.perf_counter() - start) * 1000 / len(batch)]
                    * len(batch)
                ]
        if rc or not target.exists():
            raise RuntimeError(
                f"Joern failed. Inspect {log}. Use Java 21 and Joern 4.0.718."
            )
        parts = defaultdict(list)
        lines = target.read_text().splitlines()
        if not lines or lines[-1] != "DONE":
            raise RuntimeError("Incomplete Joern export")
        for line in lines[:-1]:
            v = line.split("\t")
            parts[v[1]].append(v)
        ms = (time.perf_counter() - start) * 1000 / len(batch)
        result = []
        for i, r in enumerate(batch):
            start = time.perf_counter()
            g = project(r["code"], parts[f"{i}.c"])
            g.update(
                build=ms,
                graph=ms + (time.perf_counter() - start) * 1000,
                batch_size=len(batch),
            )
            result.append(g)
        return result


def main(a):
    folder = Path("data/processed") / a.dataset
    src = folder / "corpus.jsonl"
    checksum = digest(src)
    if checksum != json.loads((folder / "manifest.json").read_text())["corpus_sha256"]:
        raise ValueError("Corpus checksum mismatch")
    cache = Path("cache") / a.dataset
    cache.mkdir(parents=True, exist_ok=True)
    cli = a.joern.resolve() / "joern"
    if not cli.is_file():
        raise FileNotFoundError(f"{cli} missing. Run bash setup_joern.sh")
    version = sorted(p.name for p in (cli.parent / "lib").glob("*.jar"))
    if not any("joern-cli" in p and "4.0.718" in p for p in version):
        raise ValueError("Use pinned Joern 4.0.718")
    config = sha(
        [checksum, version, digest(SC), digest(Path(__file__)), a.batch, a.timeout]
    )
    desc_config = sha(
        [a.dataset, a.model, a.revision, PROMPT, digest(Path("describe.py")), a.device]
    )

    def paths(r, group):
        h = r["code_sha256"]
        return (
            cache / "pdg" / h[:2] / (r["id"] + ".json"),
            sha([config, group, h]),
            cache / "text" / h[:2] / (h + ".json"),
            sha([desc_config, h]),
        )

    stats = Counter()
    llm = None
    dest = Path("annotations") / (a.dataset + (".pilot" if a.limit else "") + ".jsonl")
    dest.parent.mkdir(exist_ok=True)
    stream = islice(rows(src), a.limit)
    tmp = dest.with_suffix(".part")
    with tmp.open("w") as f:
        while batch := list(islice(stream, a.batch)):
            group = sha([r["code_sha256"] for r in batch])
            keys = [paths(r, group) for r in batch]
            graphs = [load(p, k) for p, k, _, _ in keys]
            if not all(
                valid(g, r["code"]) and (not a.retry or g["status"] == "ok")
                for g, r in zip(graphs, batch)
            ):
                graphs = extract(batch, cli, a.timeout, cache / "last-joern.log")
                for g, r, (p, k, _, _) in zip(graphs, batch, keys):
                    if not valid(g, r["code"]):
                        raise ValueError("Invalid projection " + r["id"])
                    store(p, k, g)
            else:
                stats["graph_hits"] += len(batch)
            for r, g, (_, _, p, k) in zip(batch, graphs, keys):
                stats[g["status"]] += 1
                if a.graph_only:
                    continue
                t = dict(description=None, generation=0, status="no_graph")
                if g["nodes"]:
                    t = load(p, k)
                    if (
                        t
                        and t.get("status") == "ok"
                        and isinstance(t.get("description"), str)
                        and t["description"].strip()
                        and math.isfinite(t["generation"])
                        and t["generation"] > 0
                    ):
                        stats["text_hits"] += 1
                    else:
                        if llm is None:
                            start = time.perf_counter()
                            llm = Description(
                                a.model,
                                a.revision,
                                a.device,
                                quick=a.dataset == "pilot",
                            )
                            stats["model_load_ms"] = round(
                                (time.perf_counter() - start) * 1000
                            )
                        start = time.perf_counter()
                        try:
                            t = llm(r["code"])
                        except (RuntimeError, ValueError) as e:
                            if not stats["generated"]:
                                raise
                            t = dict(
                                description=None,
                                generation=1000 * (time.perf_counter() - start),
                                status="error",
                                reason=str(e)[:300],
                            )
                        if t["description"]:
                            stats["generated"] += 1
                        store(p, k, t)
                stats["text_" + t["status"]] += 1
                f.write(
                    json.dumps(
                        dict(
                            id=r["id"],
                            code_sha256=r["code_sha256"],
                            nodes=g["nodes"],
                            edges=g["edges"],
                            description=t["description"],
                            graph_status=g["status"],
                            text_status=t["status"],
                            timing_inputs=dict(
                                graph=g["graph"],
                                build=g["build"],
                                generation=t["generation"],
                            ),
                        )
                    )
                    + "\n"
                )
            print(dict(stats), flush=True)
    if a.graph_only:
        tmp.unlink()
        return
    if not stats["ok"] or not stats["text_ok"]:
        raise RuntimeError("No usable fusion records. Check Joern and model output.")
    tmp.replace(dest)
    dest.with_suffix(".meta.json").write_text(
        json.dumps(
            dict(config=vars(a), counts=stats, graph_key=config, text_key=desc_config),
            default=str,
            indent=2,
        )
    )
    if not a.limit:
        assemble(folder, dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dataset", choices=[*SOURCES, "pilot"])
    p.add_argument("--joern", type=Path, default=Path("tools/joern-4.0.718"))
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--limit", type=int)
    p.add_argument("--timeout", type=int, default=600)
    p.add_argument("--graph-only", action="store_true")
    p.add_argument("--retry", action="store_true")
    p.add_argument("--model", default=DEFAULT)
    p.add_argument("--revision", default=REV)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    if min(a.batch, a.timeout, a.limit or 1) <= 0 or a.limit == 0:
        p.error("Positive sizes required")
    if a.model != DEFAULT and a.revision == REV:
        p.error("Supply the model commit with --revision")
    main(a)
