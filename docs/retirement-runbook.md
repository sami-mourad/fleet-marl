# Reproduce the retirement study on CPU

![Retirement-aware policy comparisons on ordinary navigation and conflict cases](../results/retirement.svg)

**Historical archive checks.** The archive checks below require the original evidence files and matching manifest, which are outside the [source release](preview.md). The study code and summary tables are included.

Read the [results](retirement.md) and [comparison plan](retirement-plan.md). Use the repository's [Linux CPU setup](reproduce.md) and the pinned Python 3.12 environment. Use the source and evidence ZIPs from the same release. Only load checkpoints from a trusted source. File hashes check integrity, not publisher identity. The main evidence archive expands to roughly 0.9 GiB.

## Audit the original archives

From the download directory, unpack into a fresh location. Only the source and retirement archive are needed for the following checks.

```bash
set -eu
grep -E '  fleet-marl(-retirement-evidence)?\.zip$' SHA256SUMS | sha256sum -c -
python -m zipfile -e fleet-marl.zip check
python -m zipfile -e fleet-marl-retirement-evidence.zip check
cd check/fleet-marl
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
root=../retirement-evidence
python scripts/retire_report.py "$root" --replay
python scripts/late_switch.py "$root"
python scripts/shelf_report.py "$root"
python scripts/return_window.py "$root"
python scripts/retirement_plot.py ../chart.svg
cmp results/retirement.svg ../chart.svg
python scripts/conflict_view.py "$root" ../viewer.html
cmp results/conflicts.html ../viewer.html
```

The first command after setting the root audits 63 runs including three recorded-data controls. It verifies files, ordered updates, replay IDs, scenario pairing, counts, saved actors and paired finish comparisons. The replay flag also restores final checkpoints, recomputes the last finish probe and runs all saved conflict policies. The six additional late switches have their own audit. The shelf audit regenerates 64 policy-independent certificates and joint witnesses and replays 72 policy snapshots, including six archived immediate-reward actors. The return audit replays 84 snapshots on 100 fixed starts each. These are repeated evaluations of training runs. A fully independent training replication requires rerunning the commands below.

To inspect one final actor and compare it with the privileged feasibility schedules, use the following.

```bash
python scripts/conflicts.py --actor "$root/scratch/anchor-16"
python scripts/conflicts.py
python scripts/shelf_challenge.py --actor "$root/scratch/anchor-16"
```

For interactive inspection, open [conflicts.html](../results/conflicts.html) locally in a browser. It embeds the trajectories of the original six fits. No model loading or network requests are required.

## Run one comparison from scratch

```bash
python scripts/retire_study.py runs/quick-retire --seeds 16 --arms control anchor --jobs 2
```

This trains both four-agent policies through update 2,400. Each child of `runs/quick-retire/scratch` includes its own `training.json`, checkpoint, sample receipts, paired probes, case outcomes and conflict traces. Compare the two curves at matching updates. Use the variant in the saved plan when restoring the learner. Construct the original learner, call `scripts.retirement.install(model, arm)` once and only then use `scripts.qmix_probe.restore`. The actor-only execution path is unchanged.

## Rebuild all comparisons

Also verify and extract `fleet-marl-collapse-evidence.zip` alongside the retirement archive so that `../collapse-evidence` exists. It supplies the trusted original 512 and 1,200 checkpoints, the raw control experience on seeds 10–12 and the six archived immediate-reward policies. See its [reproduction guide](ablation-runbook.md) for rebuilding those inputs independently. Use an empty destination. Each output directory is write-once.

```bash
set -eu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
old=../collapse-evidence
out=runs/new-retirement
python scripts/retire_study.py "$out" --source "$old" --seeds 10 11 12 13 14 15 --arms anchor control --jobs 3
python scripts/retire_study.py "$out" --source "$old" --seeds 10 11 12 13 14 15 --arms reset scale phi count raw keep --stop 1200 --jobs 3
python scripts/retire_study.py "$out" --seeds 16 17 18 19 20 21 --arms anchor control --jobs 3
python scripts/retire_tape.py "$out" "$old"
python scripts/late_switch.py "$out" --source "$old" --jobs 3
python scripts/retire_report.py "$out" --replay --build "$out/main.csv"
python scripts/late_switch.py "$out"
python scripts/shelf_report.py "$out" --source "$old" --build "$out/shelf.csv"
python scripts/return_window.py "$out" --build "$out/returns.csv"
cmp results/retirement.csv "$out/main.csv"
cmp results/shelf.csv "$out/shelf.csv"
cmp results/return-window.csv "$out/returns.csv"
```

The audit expects the full paired design. For partial runs inspect the child receipts directly. Number of jobs controls independent CPU processes. Each process uses one Torch thread. Keep concurrent jobs within host memory limits. CPU determinism is checked against the pinned stack. Updated libraries or another numerical backend may change trajectories.

## Evidence boundaries

- The 69 completed runs or continuations comprise 48 original-seed live branches, 12 fresh fits, three recorded controls and six late switches. They account for 85,488 logged optimizer steps beyond any restored prefix. Pilot sweeps, repeated partial runs and inference-only comparisons are excluded. Four interrupted control continuations were rerun from their original source and checked against the uninterrupted historical 1,200 receipts.
- The `fork` and `late` folders begin at the indicated switch before any further update. The trained actor is initially identical to the source. The initial target gap in a switched folder already reflects the replacement value function. Compare to the `control` row for the original target. `scratch` uses new seeds from initialization. `tape` is an offline sensitivity check and its replay policy labels say recorded.
- All late-switch validation counts are in the audit output. The CSV for discounted return includes late-switch data at 1,200 and 2,400, plus arrival counts on ticks 1 through 24. The primary CSV uses blank cells for diagnostics omitted at intermediate updates. Timings include host contention and evaluation. They are unsuitable for latency claims.
- One training map owns the distance table. Recompute it before extending the method to new training maps. The validation and conflict code uses only the decentralized actor. The secondary test map remains closed. No Colab, GPU or TPU session is required.
