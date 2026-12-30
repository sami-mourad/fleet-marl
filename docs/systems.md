# From a published configuration to a Colab measurement

![Warm CPU and GPU calibration and the limits of board power measurements](visuals/guides/calibration.svg)

**First run** · Use [Systems.ipynb](../notebooks/Systems.ipynb) on a GPU. Choose one short job. If the aim is to demonstrate a complete learning and inference path in one session, use `JOB = "progress"`, `STEPS = 512`, `SEED = 10`. Use the default `"profile"` for calibration alone. Both measure real learner updates. Expect CPU collection and a single learner device.

## Run one bounded experiment

1. Download the named source ZIP and its checksum. Extract the notebook from the ZIP and keep the ZIP intact for the upload. Upload the notebook at [Colab](https://colab.research.google.com/), select a GPU runtime, and set the first cell before connecting. Paste the hexadecimal hash for **fleet-marl.zip** into `EXPECTED_SHA256`. Choose a spare session separate from other workloads.
2. Run the cells. Upload just **fleet-marl.zip** when prompted. The next cell starts a 480-second clock including isolated worker setup. Ten seconds are reserved for packaging. A worker timeout terminates its process group. Packaging, waits before that cell, download and idle time can exceed the budget. The timer cannot cap compute units. [Colab resources and limits vary](https://research.google.com/colaboratory/faq.html).
3. Check the downloaded ZIP, then disconnect and delete the runtime. Open `runs/session.json`. Check the selected device and software in `runs/budget/budget.json` and `runs/budget/run.json`. Require CUDA hardware in the receipt before describing a GPU run. The host also runs a CPU reference. Missing devices fail explicitly. A job refused for insufficient reserve still leaves a useful profile.
4. The hosted worker uses Torch 2.9.0. A local CPU rehearsal with that version and simulated upload/download completed the spatial training and actor dispatch path. Separate 512-update CPU runs on all three seeds reproduced the original validation cases exactly with the worker stack. Weight and optimizer hashes differed from the main Torch 2.16.0 CPU environment. Keep comparisons within one stack and log both versions. See the [T4 calibration and paired samples](calibration.md) for the verified CUDA path. Hosted TPU execution remains open.

The table uses paths relative to `runs/` in the downloaded archive.

| Job | What it answers | What to inspect |
|---|---|---|
| profile | Does an accelerator reduce synchronized learner time at matched batch and inputs? | `budget/budget.json` profiles, device, hashes, cold and warm timings |
| progress | Does training-only path guidance yield complete teams on this worker? | `train/training.json`, raw events, restart checkpoint, exported policy and dispatch sweeps |
| spatial | What does the shared encoder cost? | Same measurement paths, inference weights only. No optimizer restart for this variant. |
| recipe | What does the paper-inspired width, batch and learning rate cost locally? | Same paths as progress. This arm omits shaping. Match training work separately when interpreting it. |
| pipeline | Can the host overlap collection with the learner? | One seed, six waves and K2. Inspect per-mode throughput, identical work checks, policy age and live delivery p95 in `pipeline/pipeline.json`. |

For TPU use [Scale.ipynb](../notebooks/Scale.ipynb) in a **new** runtime. Select TPU, set `DEVICE = "tpu"`, `ARM = "progress"`, `SEED = 10`, and leave `TRAIN = False` for the cold and warm comparison. This runbook measures the compact flat actor. Keep shapes fixed and inspect XLA metrics, compilation, CPU fallback and version receipts. If the forecast supports it, `TRAIN = True` allows a 120-step checkpoint and a gated continuation to 512. See the [restart instructions](scale.md). Accelerator support for the spatial actor and pipeline is CUDA only. The TPU path cannot establish spatial or pipeline performance.

Use the [Linux environment](reproduce.md) locally. The CLI uses an installed worker. Run one command per fresh folder.

```bash
python scripts/session.py runs/host --job progress --seconds 120 --steps 512 --seed 10
python scripts/session.py runs/gpu --device cuda --job spatial --seconds 240 --power
python scripts/session.py runs/overlap --device cuda --job pipeline --seconds 180
python scripts/scale.py runs/xla --device tpu --arm progress --seed 10 --seconds 180
```

## What was extracted?

[POGEMA, ICLR 2025, Appendix H, Table 9 and Appendix I](https://arxiv.org/pdf/2407.14931v3#page=27) is the source of the [pinned metadata](../benchmarks/pogema.json). The release contains the extracted settings and source hash. To independently rebuild them, obtain the cited PDF, then use a separate environment if desired. No PDF reader or network is needed to run the benchmark.

```bash
python -m pip install pypdf==7.4.2
python scripts/extract.py /path/to/2407.14931v3.pdf > extracted.json
diff -u benchmarks/pogema.json extracted.json
```

The parser checks the PDF byte hash, table column order, page context, environment and compute statements. A changed revision or PDF serialization fails closed. Inspect a new revision and update the extraction separately. Published GPU hours are contextual measurements across algorithms. They cannot predict a Colab bill.

| Setting | Paper | Local recipe | Short shaped reference |
|---|---|---|---|
| Actor width, batch, learning rate | 256, 32, 0.001 | 256, 32, 0.001 | 32, 16, 0.0005 |
| Task | About 16 × 16 mazes, eight agents | 9 × 9 shelves, four agents | Same shelves |
| Inputs | Vectorized Follower preprocessing | Local 5 × 5 channels, GRU and previous action | Same as local recipe |
| Training | PyMARL2, one million environment steps in resource account, mean five GPU hours per algorithm | Custom QMIX, 500 episodes for original screen | 527 episodes, 512 updates, ~12k ticks |
| Missing metadata | Exact replay setup, implementation revision, seeds, channel details, power history | Explicit local assumptions | Same local assumptions |

The local recipe tests three extracted settings together. It lacks the benchmark's full preprocessor, exact maps, state representation and schedule. Never compare its success rate directly against the paper. For historical context, [PyMARL's QMIX configuration](https://github.com/oxwhirl/pymarl/blob/master/src/config/algs/qmix.yaml) and the [PyMARL2 configuration](https://github.com/hijkzzz/pymarl2/blob/master/src/config/algs/qmix.yaml) have their own defaults. Neither is a record of the authors' full sweep.

## Translate resource limits into operating points

[Budget calibration](../scripts/budget.py) tries the published width, rate and batch first. It measures compact shaped variants at batch sizes 32, 16 and 8 and a spatial variant at 16. It uses repeated full episodes from a frozen local shortest-path corpus. Within a candidate the CPU and CUDA learners consume the same bytes. Different batch sizes cover different amounts of experience. Record the first timed update and eight warm samples separately. The actor refresh and four-world simulation waves run on CPU. Every update includes device synchronization. The first candidate that passes the model is advisory. The job selection pins learning settings and refuses inadequate time or memory. It never silently changes the algorithm, learner batch, learning rate or training horizon.

For update count N and batch b, the serial estimate uses milliseconds throughout the right side of the first two lines.

```text
setup = learner_init + cold_update + (max(16,b) − 1) × single_episode
per_update = warm_update_p95 + four_episode_wave_p95 / 4
forecast_seconds = 10 + 1.5 × (setup + N × per_update) / 1000
max_updates = 4 × floor(max(0, (1000 × (budget_s − 10) / 1.5 − setup) / per_update) / 4)
```

The extra cold update and 50% margin are deliberate allowances. The script takes one solo timing and four wave timings. This is an estimate. It excludes explicit per-update costs for validation, replay copies, shaping, serialization and logging. Systems jobs additionally reserve 15 s for downstream work. Measured CUDA peak tensor allocation and sampled CPU RSS answer different memory questions. Neither establishes guaranteed headroom. A CUDA memory failure can interrupt the calibration. Use the recorded failure and retry a smaller explicit profile. The CLI `budget.py --seconds` is an estimate for a subsequent run. The session wrapper enforces the worker timeout.

On this CPU host, a 90 s, 2,048 MiB forecast at 512 updates rejected the wide recipe (~165 s), admitted compact batch 32 (~32 s), compact 16 (~26 s), compact 8 (~21 s) and spatial 16 (~51 s). These are forecasts, not measured training durations. Use compact batch 16 for the learning comparison because it has matched learning evidence. The wall time for those three shaped fits was 11.0–11.1 s per training loop, excluding startup and the final evaluation. No adjustment to learning rate follows mathematically from changing hardware.

### Sharing, chunk size and freshness

For this fixed schema a 256-row ring holds 10,543,104 bytes of episode data before auxiliary state. Eight complete episodes are 329,472 bytes. A batch of 16 read once is 658,944 bytes. This counts logical payload and excludes duplicate host/device buffers and object overhead. Reusing an on-policy trajectory across parameter versions calls for an explicit learning design. The live pipeline uses a common off-policy stream, a bounded queue and behavior stamps. It does not mix unversioned data from independent training populations.

With one outstanding call, D bytes per episode and B Mbit/s, model delivery in milliseconds as `local + sender + hold + reserve + 8KD/(1000B)`. At 85 Mbit/s, 2 ms local cost, 11 ms sender, 9 ms hold and 4 ms reserve, K2 estimates 33.75 ms and K4 41.50 ms. These are synthetic assumptions. Use the [measured guard](guard.md) for replay and a separate [live crossover](crossover.md) for collection. A four-world wave, K2 transfers and a 16-episode learner batch can coexist. None requires slicing the GRU history. Do not add independent p95 values and call the sum an end-to-end percentile.

### Sampling and power

A 40 ms service budget does not set an observation rate. A strictly periodic controller with a 40 ms **period** samples at 25 Hz. The ideal Nyquist frequency would be 12.5 Hz under uniform, band-limited sampling. POGEMA ticks have no calibrated physical duration. Bursty queues and discrete collisions are not band-limited telemetry. Log individual events, actual gaps and missed decisions. If using a physical sensor, specify its bandwidth, anti-alias filtering, clock alignment and jitter before changing the cadence. See the [sampling theorem](https://www.dspguide.com/ch3/2.htm).

[Power sampling](power.md) integrates adjacent valid board readings only. It includes CPU phases within the observation period. Two-second polling cannot resolve a 40 ms burst. Report coverage, gaps, unknown energy and meter overhead. For energy per fresh tick, isolate a single well-covered interval and align its event counts. Avoid dividing mixed-session energy by one candidate's update count.

## Verify, then describe the result

For a downloaded Systems archive, extract it into a new directory and use the same release. Check `session.json`, the source hash, device identity, manifests, budget, valid tick counts and power coverage. The local CLI verifies a completed child with `python -m fleetbench verify path/to/runs/budget`. Repeat for each completed child. The dispatch record gives per-size p50, p95, p99, maximum, late counts, policy disagreements against CPU, input bytes and action payload bytes. The first call per shape is excluded. Replaying recorded previous actions is a timing and parity check. Policy quality comes from separate closed-loop validation.

A defensible hosted claim should specify the Colab device model, runtime stack, task and exact clock, batch and process configuration, number of samples and seeds, traffic assumptions, deadline misses, and the first failing load. If no measured load failed, report the largest observed passing point. A simulated service boundary does not certify a production vehicle, a real network or an entire system.
