"""One reproducible entry point. Run from the extracted rqexp folder."""

from pathlib import Path
import argparse, sys, subprocess, time, json, platform, os, shutil
import pandas as pd
from prepare import SOURCES, digest
from evidence import report


def call(*args):
    print("+", *args, flush=True)
    subprocess.run(list(map(str, args)), check=True)


def py(*args):
    call(sys.executable, *args)


def check_setup(ds, device, batch):
    data = "devign" if ds == "pilot" else ds
    folder = Path("data/processed") / data
    if not (folder / "corpus.jsonl").exists():
        py("prepare.py", data)
    py("verify.py", data)
    call("bash", "setup_joern.sh")
    py("get_encoder.py")
    if ds == "pilot":
        py("pilot.py")
    h = next(
        l.split()[0]
        for l in Path("weights.sha256").read_text().splitlines()
        if l.endswith("model.safetensors")
    )
    py(
        "annotate.py",
        ds,
        "--batch",
        batch,
        "--model",
        "models/chat",
        "--revision",
        h,
        "--device",
        device,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "stage",
        choices=[
            "prepare",
            "train",
            "rq1",
            "rq2",
            "rq3",
            "rq4",
            "all",
            "aggregate",
            "transfer",
        ],
    )
    p.add_argument("dataset", choices=[*SOURCES, "pilot"])
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--seeds", type=int, nargs="+", default=[17, 23, 37, 41, 53])
    p.add_argument("--device", default=None)
    p.add_argument("--batch", type=int)
    p.add_argument("--batches", type=int, nargs="+")
    p.add_argument("--repeats", type=int)
    p.add_argument("--target", choices=SOURCES)
    p.add_argument("--epochs", type=int)
    p.add_argument("--skip-fresh", action="store_true")
    a = p.parse_args()
    if not Path("lines.sc").exists():
        p.error("Run inside rqexp")
    if a.device is None:
        import torch

        a.device = "cuda" if torch.cuda.is_available() else "cpu"
    ds = a.dataset
    pilot = ds == "pilot"
    batch = a.batch if a.batch is not None else (60 if pilot else 32)
    repeats = a.repeats if a.repeats is not None else (1 if pilot else 5)
    epochs = a.epochs if a.epochs is not None else (1 if pilot else 3)
    batches = a.batches or ([8] if pilot else [1, 8, 32])
    if min(batch, repeats, epochs, *batches) < 1 or len(set(batches)) != len(batches):
        p.error("Positive sizes and unique batches required")
    run = Path("runs") / ds / str(a.seed)
    root = Path("results") / ds / str(a.seed)
    source = Path("data/processed") / ds / "experiment.jsonl"
    if a.stage in ("prepare", "all"):
        if run.exists():
            p.error(
                "Run already exists. Use rq1–rq4 on the frozen run, or choose another seed."
            )
        start = time.perf_counter()
        check_setup(ds, a.device, batch)
        (source.parent / "preparation.json").write_text(
            json.dumps(
                dict(
                    elapsed_s=time.perf_counter() - start,
                    batch=batch,
                    device=a.device,
                    scope="includes downloads or cache hits",
                )
            )
        )
    if a.stage in ("train", "all"):
        if not source.exists():
            p.error("Run prepare first")
        start = time.perf_counter()
        py(
            "experiment.py",
            "--data",
            source,
            "--device",
            a.device,
            "--encoder",
            "models/codebert-base",
            "--seed",
            a.seed,
            "--epochs",
            epochs,
            "--out",
            run,
        )
        manifest = dict(
            training_and_replay_s=time.perf_counter() - start,
            python=platform.python_version(),
            pilot=pilot,
            data_sha256=digest(source),
            scripts={
                x.name: digest(x)
                for x in [
                    *Path(".").glob("*.py"),
                    Path("lines.sc"),
                    Path("weights.sha256"),
                ]
            },
        )
        (run / "provenance.json").write_text(json.dumps(manifest, indent=2))
        shutil.copy2(f"annotations/{ds}.meta.json", run / "annotation_config.json")
        from importlib.metadata import distributions

        (run / "environment.txt").write_text(
            "\n".join(
                sorted(x.metadata["Name"] + "==" + x.version for x in distributions())
            )
        )
    if a.stage in ("prepare", "train"):
        return
    if a.stage == "aggregate":
        if pilot or len(set(a.seeds)) != len(a.seeds):
            p.error("Use independent full runs")
        for q in ["rq2", "rq4"]:
            folder = Path("results") / ds / "aggregate" / q
            folder.mkdir(parents=True, exist_ok=True)
            frames = []
            for seed in a.seeds:
                m = Path("results") / ds / str(seed) / q / "fresh"
                if not (m / "COMPLETE").exists():
                    raise ValueError(f"Incomplete {m}")
                from verify_evidence import check as verify_timed

                verify_timed(m.parent.parent, q)
                clocks = pd.read_csv(m / "clocks.csv")
                if set(clocks.seed) != {seed} or "learned" not in set(clocks.method):
                    raise ValueError("Missing paired learned policy")
                frames.append(clocks)
            clocks = pd.concat(frames)
            if clocks.order.nunique() != 1:
                raise ValueError("Workloads differ")
            clocks.to_csv(folder / "clocks.csv", index=False)
            from paired_stats import summarize

            summarize(ds, a.seeds, q, folder, clocks)
            print(folder / "bounds.csv")
        return
    if not (run / "decisions_0.01.csv").exists():
        p.error("Complete training first")
    if a.stage == "transfer":
        if pilot or not a.target or a.target == ds:
            p.error("Supply a different prepared --target")
        dest = root / "rq4" / ("transfer_" + a.target)
        dest.parent.mkdir(parents=True, exist_ok=True)
        py(
            "transfer.py",
            run,
            Path("data/processed") / a.target / "experiment.jsonl",
            dest,
        )
        return
    for q in (["rq1", "rq3", "rq2", "rq4"] if a.stage == "all" else [a.stage]):
        folder = root / q
        report(run, folder, q)
        if pilot and q == "rq3":
            from check_router import check

            check(run, folder)
        if q in ("rq2", "rq4") and not a.skip_fresh:
            from fresh import paired

            fresh = folder / "fresh"
            if fresh.exists():
                raise FileExistsError(
                    f"Archive {fresh} before repeating the timed study"
                )
            paired(
                run,
                ds,
                fresh,
                a.device,
                [batch] if q == "rq2" else batches,
                repeats,
                ["cold"] if q == "rq2" else ["cold", "warm"],
            )
            from verify_evidence import check as verify_timed

            verify_timed(root, q)
        from summarize import tables

        tables(root, q)
        print("Evidence:", folder, flush=True)


if __name__ == "__main__":
    main()
