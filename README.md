# ContextVul
When Is More Context Worth Its Cost?

# rqexp • Selective context acquisition

Run the 60-function integration pilot before any full experiment. The pilot takes only Devign training examples, one per connected duplicate/commit group. It has separate training, calibration, late and early routing, mock validation and mock test partitions. No official validation or test function enters the pilot. Pilot labels and timings cannot support a research conclusion.

## Install on Linux x86-64 or WSL2

Use a fresh directory to protect earlier results. The ZIP already contains the rqexp directory. Example setup for a Linux shell with Python 3.10, Java 21, curl, unzip and sha256sum available on PATH follows. Use an ordinary user account. Keep temporary files, corpus and caches on local Linux storage. The sources are parsed as data. The package does not compile or execute downloaded functions.

```bash

python3.10 -m venv .venv
python3.10 -m venv .venv
source .venv/bin/activate
cd rqexp


python -m pip install --upgrade pip
python -m pip install -r requirements.txt
java -version
python -c 'import torch; print(torch.__version__, torch.cuda.is_available())'
```
<!-- openjdk version "21.0.13.1" 2026-11-17
OpenJDK Runtime Environment (build 21.0.13.1+2-1-22.04.1-Ubuntu)
OpenJDK 64-Bit Server VM (build 21.0.13.1+2-1-22.04.1-Ubuntu, mixed mode, sharing) -->


If your previous project still exports a Java 17 JAVA_HOME, replace it with Java 21 and put its bin directory first on PATH. On Ubuntu x86-64 with OpenJDK 21 installed, for example:

```bash
export JAVA_HOME=/usr/lib/jvm/java-21-openjdk-amd64
export PATH="$JAVA_HOME/bin:$PATH"
```

The previous joern-cli folder is ignored. The new installer verifies the SHA-256 of Joern 4.0.718 from its Linux x86-64 GitHub release. Model downloads are pinned to specific Hugging Face commits with local SHA-256 checks in weights.sha256. Allow several GB of downloads and additional space for unpacking, models, graphs and per-run evidence. No model or dataset weights are in the source ZIP. For CPU-only testing you can install the PyTorch CPU wheel first.

You may copy the previous data/processed/devign, reveal and primevul folders into data/processed under this new directory. Required files are corpus.jsonl, stats.json and manifest.json. Do not copy previous annotations, experiment files, caches, virtual environments or trained heads. Preparation verifies existing corpora, or downloads and processes the selected corpus automatically.

## Start here

```bash
python3 -B test_model.py
python3 -B test_pipeline.py
python3 -B test_routes.py
python3 -B test_stats.py
python3 -B test_offline.py
python3 -B replicate.py all pilot
python3 -B verify_evidence.py pilot
python3 -B summarize.py pilot
```

The final command downloads missing data and tools, builds a training-only pilot, computes graphs and descriptions, assembles files, trains for one epoch and executes RQ1 through RQ4. It uses CUDA when available. Specify --device cpu if necessary. The pilot uses 60 rows, 8 mock test functions, one repeat, a 4-token generation cap and a 192-token total context budget for TinyLlama. The full experiments use a maximum of 96 generated tokens with the checkpoint context limit. The pilot is deliberately small. A selected policy can be infeasible, and the script records that outcome without substituting a favorable policy.

To run the same pilot progressively, use these commands INSTEAD of all. Choose an unused seed/output location if repeating training. Existing run folders and fresh measurements are protected.

```bash
python3 -B replicate.py prepare pilot
python3 -B replicate.py train pilot
python3 -B replicate.py rq1 pilot
python3 -B replicate.py rq2 pilot
python3 -B replicate.py rq3 pilot
python3 -B replicate.py rq4 pilot
```

Inspect results/pilot/17/rq2/fresh/clocks.csv and paired.csv. Check results/pilot/17/rq4/fresh as well. If a timed process was interrupted, preserve its incomplete fresh directory under another name and repeat only the affected question. Completed timed studies have a COMPLETE marker. If preparation was interrupted, repeat prepare. The cache revalidates groups and descriptions. A failed training run requires a clean output directory. Commands with --skip-fresh create only offline evidence. For RQ4 this skips the central measurement.

## Full study

Read STUDY.md and freeze the protocol first. These commands illustrate Devign using the default seed 17. Substitute reveal or primevul as needed. Prepare once, then train once per seed. The full primary run uses a packing capacity of 32 functions per Joern process and five repeats. The RQ4 default covers capacities 1, 8 and 32 with cold and warm graphs. A fresh process per graph can be extremely expensive. Use a short trial for planning before committing the full matrix. Explicit --batches 8 32 narrows RQ4 and must be documented. Capacity controls Joern packing, not GPU minibatching.

```bash
python3 -B replicate.py prepare devign --batch 32
python3 -B replicate.py train devign --seed 17 --epochs 3
python3 -B replicate.py rq1 devign --seed 17
python3 -B replicate.py rq2 devign --seed 17 --batch 32 --repeats 5   # here we are
python3 -B replicate.py rq3 devign --seed 17
python3 -B replicate.py rq4 devign --seed 17 --batches 1 8 32 --repeats 5
```

To finish independent replicates after the seed-17 commands above:

```bash
set -e
for seed in 23 37 41 53; do
  python3 -B replicate.py train devign --seed "$seed"
  for q in rq1 rq2 rq3 rq4; do
    python3 -B replicate.py "$q" devign --seed "$seed"
  done
done
python3 -B replicate.py aggregate devign
```

Frozen transfer after preparing ReVeal:

```bash
python3 -B replicate.py prepare reveal
python3 -B replicate.py transfer devign --target reveal --seed 17
```

Repeat transfer for each seed. The source checkpoint, calibration, source policy splits, price, cost scale and thresholds are retained. The source regression trees are reconstructed deterministically. Compare with separately trained target runs restricted to the same retained IDs. Transfer produces replay predictions and metrics. It does not measure new target wall times. For optional near-duplicate flagging run the following separately on a machine with enough RAM for the in-memory five-gram index:

```bash
python3 -B audit.py data/processed/devign/corpus.jsonl runs/devign/17/assignment.csv near_devign.csv
```

## Where evidence goes

Tables named table_*.csv and table_*.tex summarize paired changes, replay and fresh execution. They are descriptive. Keep the validation status, regime and pilot designation when reporting them. The aggregate command handles uncertainty.

The run root is runs/DATASET/SEED. The evidence root is results/DATASET/SEED. All times are in milliseconds unless a field states otherwise.

| Folder | Main files | Interpretation |
|---|---|---|
| rq1 | transitions.csv, context.csv, controls.csv, availability.csv, medians.csv, timing.csv, rq1_cost.csv | Per-class changes, length bands, cosine similarity, graph availability and operation breakdown |
| rq2 | comparisons.csv, validation.csv, paths.csv, paired_effects.csv, fresh/clocks.csv, fresh/paired.csv | Validation-locked predictive trade-off, actual elapsed savings, missed positives, work avoided |
| rq3 | comparisons.csv, paths.csv, localization.csv, by_length.csv | Policy and representation ablations, usefulness of intermediate work, exceptions to length routing |
| rq4 | fresh/clocks.csv, fresh/paired.csv, fresh/environment.json, transfer_TARGET | Cold versus warm graphs, capacity, replay differences, frozen transfer |
| results/DATASET/aggregate/rq2 and rq4 | clocks.csv, bounds.csv | Paired resampling using fresh predictions and times, diagnostic flags |

Fresh per-function files include ID, group, requested path, graph request, generation attempt, failure, graph digest, prediction, thresholded alert and router time. A path is a request, so use failure and gen as well. Compare all arms on identical IDs. For warm graph results add setup cost once if evaluating a first run. Baseline M means direct fusion for every function with fallback on failure. overflowM escalates beyond 510 tokens. learned is the selected policy. S uses the leading and trailing 255 tokens when necessary. W averages all token vectors with a dedicated trainable head. sharedW applies the S head and S threshold to complete pooled tokens. L performs graph-wide propagation and a localized slice readout. CG removes generated text from fusion. NoEdge still uses slice membership from the graph.

The root run retains offline_costs.json (model initialization, training epochs, complete traces, calibration and router fitting), assignment.csv, config.json, heads.pt, calibration.json, scale.txt, validation.csv, decisions_0.01.csv, traces.csv, labels.csv, scores.csv, timing.csv, environment.txt and provenance.json. Scores and timing files use this package's own schema. Policy training precedes threshold selection. Validation determines the final price and threshold for each FPR ceiling. Test labels are used for reporting. Re-running an RQ command reads locked outputs. Avoid any design changes driven by confirmatory test reports.

## Implementation and troubleshooting

- prepare.py reads fixed Devign, ReVeal and PrimeVul releases. Original train, validation and test boundaries are prioritized test first. Lexical duplicate and available shared commit groups are joined transitively. ReVeal has no confirmed commit identifier. See results/datasets/splits.csv after downloading. The corpus tokenizer is used for preliminary lengths. Actual neural analysis recomputes token counts with the CodeBERT tokenizer.
- setup_joern.sh and lines.sc use the C frontend, dependence overlay and FlatGraph traversal. Each temporary file is one function. When troubleshooting, inspect cache/DATASET/last-joern.log and fresh/joern.log. A timeout is a charged failure. A broken CLI or incomplete export stops the run. Nonunique methods, missing cross-line edges and invalid spans are checked. Use the same packing capacity to reuse cached graph batches. Regrouping can change graph identities.
- annotate.py stores verified line graphs in cache/DATASET/pdg and descriptions in cache/DATASET/text. Source offsets refer to normalized text. Same-line edges collapse. Return anchors take priority over calls on the same line. Missing graphs stay in the workload. No anchor falls back at L, while direct fusion remains possible. Annotations are automatically joined by assemble.py. Do not run assembly before annotation or manually create empty files.
- describe.py uses greedy local TinyLlama. It receives source only. The first generation exception halts preparation. Subsequent errors are recorded. The selected public checkpoint differs from official Meta Llama. Do not change the generator between methods. Changing model, device or hardware warrants a new preparation directory, especially for timing comparisons.
- experiment.py and timing.py produce counterfactual paths for training and replay. The first decision uses no graph properties. Replay uses amortized Joern charges and representative router costs. fresh.py executes decisions before graph construction, only compacts requested functions, and times the resulting raw workload with resident models. It is restricted to fixed labeled benchmark partitions. Do not interpret pilot or replay timing as evidence of deployment speed.
- The price grid is 0, .001, .003, .01, .03, .1, .3, 1. Infeasibility is recorded when no price meets the validation recall margin. Validation requires both classes, and each calibrated state requires both classes among successfully represented calibration rows. The primary alert threshold may be infinite if the FPR ceiling allows no positive alerts. Check direct recall before interpreting relative performance.

## CPU and restart notes

This build was tested with Python 3.10.22, Java 21 and the x86-64 Joern distribution. A memory-constrained CPU environment can run out of memory when TinyLlama, CodeBERT and the JVM are resident together. For a small pilot the following limits kept the Java processes smaller during the fresh measurement. If the JVM cannot finish the graph build, increase the heap or provision more RAM. Keep the same settings across compared methods. Avoid placing large virtual environments and caches on RAM-backed filesystems.

```bash
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export JAVA_TOOL_OPTIONS="-XX:ActiveProcessorCount=2 -Xmx800m"
python3 -B replicate.py all pilot --device cpu
```

On an RTX 4090, use --device cuda and choose a Java heap suitable for the largest batch. The CPU limits above are a tested small-run workaround. They are not recommended defaults for a full benchmark.

The RQ3 pilot consistency test evaluates all price rules on mock validation only. It checks row-wise decisions against batched decisions, then reproduces calibration-based validation thresholds, recall, FPR and replay costs. It runs even when no learned price is eligible. RQ2 and RQ4 then retain INFEASIBLE.txt and time only the fixed methods. Never rename overflowM to learned. For the primary claim absence of an eligible rule is itself a negative result.

In the fresh folders a COMPLETE marker records the identical ordered ID digest after all requested method pairs finish. Directory names are exclusive to protect measurement history. An interrupted timed run should be archived intact and the complete pair rerun. Run all measurements on an idle machine, without competing training or inference jobs. For scientific replication record the Java heap, power mode, accelerator driver and all environment variables that affect scheduling.
