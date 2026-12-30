# Should this QMIX run use an accelerator?

![Warm CPU and GPU calibration and the limits of board power measurements](visuals/guides/calibration.svg)

Start with [Scale.ipynb](../notebooks/Scale.ipynb). Its default session measures one CPU reference and one selected accelerator. **Online training is off.** The aim is to find out whether enough work fits into a short session to justify the accelerator's startup cost. The [paired T4 calibration](calibration.md) measured optimizer update time in a separate worker. This scale probe does not measure improved coordination.

## One short session

1. Before connecting, choose one runtime. Start with a GPU for the first trial. Use TPU in a separate session to measure the extra XLA compilation cost. Set `DEVICE = "cuda"` or `"tpu"` in the first cell. For a local rehearsal, the script below accepts `cpu`.
2. Keep `BATCH = 16`, `WORLDS = 4`, `STEPS = 512` and `TRAIN = False`. The step count sets the comparison horizon. Each device performs just **one cold and eight warm synchronized updates** on the same frozen rows.
3. Upload the trusted `fleet-marl.zip` release and compare its SHA-256 against the release checksum. Run the final cell. The notebook uses the [isolated worker setup](../scripts/colab_setup.py) and downloads a separate evidence ZIP, including failure records.
4. Check the ZIP and release the runtime promptly. The default 480-second work budget starts in the last cell, includes setup and reserves ten seconds for packaging. The maximum is 600 seconds. A watchdog stops the current worker on timeout. Connection time, waiting between cells, downloads and any idle session can cost extra. This timer cannot enforce a credit limit or disconnect the runtime.

For one session that also attempts online training, set `TRAIN = True` before setup. Choose `STEPS = 120` for the shortest standard pilot, or leave 512 to allow an extension. These are absolute optimizer-step budgets. The script checks estimated time before starting each chunk. A completed pilot survives a timeout in the extension.

## Read the decision

Open `runs/scale/scale.json`. The profiler runs CPU first in the same worker environment. Corpus hashes, batch sizes and sampled valid ticks must match. The first update is cold. Warm time includes tensor transfers, recurrent forward and backward passes, Adam and device synchronization.

| Output | Interpretation |
|---|---|
| `warm_rate_ratio` | Requested device's valid sampled ticks/s divided by CPU's at the same batch size. |
| `projected_ratio` | Estimated CPU seconds divided by estimated device seconds over the planned updates, including startup. |
| `prefer_accelerator` | True when estimated accelerator time is more than 10% lower. Otherwise prefer CPU for this budget. |
| `pilot`, `extension` | Observed wall seconds, accepted updates/s, cumulative fresh ticks and validation team outcomes for completed chunks. |

For N updates across C fresh processes, the estimate is `C × (overhead + cold) + (N − C) × warm p95`. Overhead is observed probe wall time outside updates. Eight warm samples give a rough screen. Simulation and evaluation are absent from that estimate. The extension also considers measured pilot wall time per accepted step, taking the slower forecast. Each admission reserves 50% extra time plus ten seconds. Installation time reduces available time separately.

A device mismatch fails the job. An unfavorable projection skips accelerator training. `ALLOW_SLOWER = True` allows an intentional hardware trial with the time guards still active. Inspect TPU compiler and fallback counters in `tpu/xla-metrics.txt`. Host RSS cannot establish TPU memory headroom.

## Linux commands and recovery

Use the matching [local worker](../notebooks/README.md) and a fresh output directory. The CLI timer covers profiling and any requested training.

```bash
python scripts/scale.py runs/rehearsal --device cpu --seconds 90
python scripts/scale.py runs/gpu --device cuda --seconds 180 --batch 16 --worlds 4 --steps 512 --train
python scripts/scale.py runs/tpu --device tpu --seconds 180 --batch 16 --worlds 4 --steps 512 --train
```

Run only the relevant command. For a downloaded pilot, extract the trusted ZIP so that `runs/scale/pilot` sits under the project root. Verify the manifest and source match. Keep both checkpoint files together. To extend the default 120-step GPU pilot under a new three-minute Linux timeout, run the following in the same software and hardware configuration.

```bash
python -m fleetbench verify runs/scale/pilot
timeout --signal=KILL 180s python scripts/qmix_probe.py runs/continued \
  --device cuda --seed 7 --arm base --batch 16 --worlds 4 --steps 512 \
  --resume runs/scale/pilot/checkpoint.pt --save
python -m fleetbench verify runs/continued
```

Match the original device, seed, algorithm, batch size and worlds. Resume only from a completed chunk with a verified manifest. The new cap must exceed the saved step and be divisible by the world count. An interrupted run without its final manifest is diagnostic evidence only.

The simulator and actor stay on CPU. Increasing worlds delays weight refresh. Changing batch size changes sampled work and possibly replay warm-up. Treat either change as a new learning experiment. Compare `base` with optional `progress` shaping under matched settings and independent seeds. Track all-agent validation completion and individual arrivals at equal fresh ticks. A faster learner can still leave every team unsuccessful.
