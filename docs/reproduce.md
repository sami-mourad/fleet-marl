# Reproduction runbook

![An interrupted learner and a continuous run must agree after recovery](visuals/guides/recovery.svg)

The project runs from a checkout. Use a dedicated Python 3.12 environment. Each CLI invocation creates its own output directory and refuses to overwrite an existing path. Do the archived audit and new experiments in separate directories.

## Linux CPU reference

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.16.0+cpu
python -m pip install -r requirements-linux-cpu.lock
python -m pip check
python -B verify.py
python -B diagnose_teacher.py
FLEET_TEST_RAY=1 python -m pytest -q
ruff check .
ruff format --check .
```

The lock records installed versions in the measured Linux environment. The CPU Torch wheel uses the PyTorch index, so install it first. If an operating system lacks the venv bootstrap package, install the matching Python venv support or use a working pip interpreter with `python -m pip --python .venv/bin/python install pip` after creating an environment with `--without-pip`. For a portable check with different library versions, use the [quick start](../README.md). Compare within that environment and record it separately.

## Historical pilot archive

The [release guide](preview.md) covers the source ZIP and checksum. The original pilot evidence archive is excluded. Skip to **Generate new measurements** to run locally without it.

Place `fleet-marl-evidence.zip` alongside the source folder. In the source root use a fresh extraction path. The full archive contains raw JSONL, plans, CSV, summaries and the CPU checkpoint. Only open checkpoints from a trusted origin. The audit reads hashes and logs without deserializing model weights.

```bash
python -m zipfile -e ../fleet-marl-evidence.zip evidence
python scripts/audit.py evidence/runs --save evidence/check.json
python scripts/report.py evidence/runs evidence/diagnostics.html
python -m fleetbench verify evidence/runs/resumed --against evidence/runs/team
```

The audit checks the exact set of 21 run directories and their recorded source. It regenerates the frozen corpus from each of five seeds, checks every returned slice against its expected bytes and recomputes rates, paired effects, the 83-step restart comparison and 48 adaptive decisions. The report checks the control perturbations and the held-out window summaries. The manifests detect accidental changes. They do not authenticate authorship.

## Generate new measurements

Use a quiet host and record contention. These are independent commands. For profiles, repeat without tracing for primary rates. The optional `--trace` adds one extra instrumented step outside the measurements.

```bash
python -m fleetbench profile runs/cpu --repeats 50
python -m fleetbench profile runs/trace --batches 8 --repeats 10 --trace
python -m fleetbench train runs/solo --agents 1 --stage 0 --heldout --checkpoint-at 0
python -m fleetbench train runs/team --heldout
python -m fleetbench train runs/resumed --resume runs/team/checkpoint-37.pt
python -m fleetbench verify runs/resumed --against runs/team
```

The two `--heldout` commands reproduce the initial test. Omit the flag during development. The [fixed interaction budget](validation-plan.md) uses the validation split only.

```bash
df -h /dev/shm
python -m fleetbench bench runs/replay --arms L P PS R RS --workers 1 --k 4 --q 1 --replicates 5
python -m fleetbench live runs/live --arms L P PS R RS --workers 1 --k 4 --q 1 --replicates 5
python -m fleetbench tune runs/tune --arm PS
python -m fleetbench tune runs/limited --arm PS --bandwidth-mbps 100
python -m fleetbench verify runs/tune
python -m fleetbench verify runs/limited
```

For two collectors, choose fresh output names and use `--workers 2`. Keep the number of episodes and updates fixed. The single-process reference always has one producer. Validate actual CPU affinity, host memory, available shared memory and Ray's 128 MiB object store separately. The reference had 3,886 MiB of tmpfs. Ray's native object-store placement is version dependent. The application pool refuses a read-only mount. Use `--arms L P` and `--arm P` to omit explicit shared memory.

### XLA CPU graph check

Use a separate interpreter. The test deliberately requires the XLA CPU backend. It measures numerical differences and collects compilation counters. It cannot measure a TPU. CPU affinity in the archived probe was restricted to logical CPUs 0 and 1. Choose available cores if these are unavailable.

```bash
python scripts/colab_setup.py .venv-xla cpu
.venv-xla/bin/python -m pip install torch_xla==2.9.0
taskset -c 0,1 .venv-xla/bin/python -B scripts/xla_cpu.py runs/xla-cpu
```

The local three-update probe used the same initial parameters and two frozen episodes. The maximum absolute loss difference from native Torch was about 0.000012. XLA logged eight compilations, twelve executions and six scalar reads. Treat this as a compatibility diagnostic. See the [separate hardware runbooks](../notebooks/README.md).

## Failure handling

- **No completed manifest** means the run is ineligible. Preserve its partial files and `failure.json` if present. Use a fresh directory when retrying. Never pool surviving rows from an incomplete arm with successful pairs.
- **Changed replay bytes or loss** invalidate the comparison. Inspect the first differing `seed`, `index`, ordered `ids`, delivery `offset`, slot `generation`, policy and digest. Reproduce that seed with L first.
- **Worker exit, timeout or stale generation** aborts the current barrier. The caller closes all owned workers and mappings. No partial batch reaches the optimizer. Use an outer process timeout for startup and native calls.
- **Resume failure** requires the matching checkpoint and sidecar, task, seed and software environment. The target update cap is cumulative. A hash mismatch requires a known-good copy.
- **Age budget failure** is a result. Inspect `decisions.jsonl`, worst-window p95 and rejected configurations. Keep the baseline and all failed policies in the report.
