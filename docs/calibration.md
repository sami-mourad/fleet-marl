# When does the T4 help?

![Warm CPU and GPU calibration and the limits of board power measurements](visuals/guides/calibration.svg)

**The answer changed with the model.** In one Colab session, the T4 reduced warm optimizer time for the wide recipe and spatial model. The CPU finished the compact Progress updates faster at all three tested batch sizes. A second process gave the same ordering. This is a short hardware check with a fixed execution order. Both probes shared a host.

[Paired samples and forecasts](calibration.json) · [Launch instructions](systems.md) · [Calibration code](../scripts/budget.py)

## First GPU call in a fresh worker

The original run stopped with `Invalid device argument` during the first reset of CUDA peak-memory statistics. A diagnostic in a fresh process found the GPU available with `torch.cuda.is_initialized()` false. The reset reproduced that error. After `torch.cuda.init()`, initialization reported true and the same reset on device zero succeeded. The repair initializes CUDA before resetting counters. Startup is included in the worker wall clock and excluded from timed model construction.

Two new worker processes each completed all five CPU/CUDA pairs. The first repeated the original calibration command. The second ran the profile launcher with an already installed worker. This tested the same calibration and launcher code included here. The interactive notebook, setup timing and optional power monitor were outside the second worker's measurement. The raw session and notebook outputs are excluded. The [regression test](../tests/test_budget_cuda.py) exercises call order without requiring a GPU.

## Matched update profiles

Tesla T4, CUDA 12.6, Torch 2.9.0+cu126, Python 3.13.18, NumPy 2.6.0, one Torch CPU thread. Seed 10. The CPU ran first within each pair. The payload hashes and sampled tick counts agree across devices and workers for each configuration. Each probe measured one cold update separately. All values below are **warm p95 milliseconds**, interpolated within the indicated sample count.

| Model | Batch | Direct CPU, 20 | Direct T4, 20 | Launcher CPU, 8 | Launcher T4, 8 |
|---|---:|---:|---:|---:|---:|
| Wide recipe | 32 | 240.08 | 75.09 | 188.73 | 50.09 |
| Progress | 32 | 30.40 | 40.74 | 30.86 | 48.07 |
| Progress | 16 | 31.29 | 43.01 | 26.22 | 49.21 |
| Progress | 8 | 21.27 | 46.31 | 25.07 | 48.77 |
| Spatial | 16 | 63.01 | 49.36 | 67.46 | 47.75 |

A 512-update run was **forecast**, with a 2,048 MiB limit. Every profile met its own forecast allowance. The direct CUDA recipe forecast was 79.19 seconds against 600 seconds. The launcher's allowance was 469 seconds. Recipe 32 was selected first by configuration order. The probes establish neither time to a quality threshold nor a 40 ms inference guarantee. Short p95 estimates vary, especially with eight observations.

## Check the table without a GPU

Run from the source directory. This recomputes the p95s from all 280 warm samples and checks the pairing.

```bash
python3 -I -B - <<'PY'
import json, math
from pathlib import Path
rows = json.loads(Path("docs/calibration.json").read_text())["profiles"]
assert len(rows) == 20
inputs = {}
seen = set()
for r in rows:
    key = (r["arm"], r["batch"])
    sample = (r["input_sha256"], r["sampled_ticks_per_update"])
    assert inputs.setdefault(key, sample) == sample
    seen.add((key, r["worker"], r["device"]))
    values = sorted(r["warm_times_ms"])
    assert len(values) == {"direct": 20, "launcher": 8}[r["worker"]]
    q = 0.95 * (len(values) - 1)
    i = int(q)
    p95 = values[i] + (values[i + 1] - values[i]) * (q - i)
    assert math.isclose(p95, r["p95_ms"], abs_tol=1e-9)
    print(r["worker"], *key, r["device"], round(p95, 2))
assert len(inputs) == 5 and len(seen) == 20
PY
```

## Repeat on a provisioned CUDA worker

Run from a fresh extraction with the [CUDA environment](../notebooks/README.md). These separate processes run short optimizer probes. For Colab, [Systems.ipynb](../notebooks/Systems.ipynb) starts the profile via its own setup and watchdog. Use the checksum for the attached source ZIP.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/budget.py runs/direct --device cuda --seed 10 --steps 512 --repeats 20 --seconds 600
python scripts/session.py runs/host --device cuda --job profile --seed 10 --steps 512 --seconds 480
```
