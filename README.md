# Fleet MARL

**Can a team learn when to yield, and can the runtime deliver that decision in time?**

[![Linux controls](https://github.com/sami-mourad/fleet-marl/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/sami-mourad/fleet-marl/actions/workflows/ci.yml) · [v0.1.0](https://github.com/sami-mourad/fleet-marl/releases/tag/v0.1.0) · [Quick check](docs/preview.md) · [Results](results/README.md) · [Architecture](docs/architecture.md) · [Colab](docs/systems.md) · [Licensing](NOTICE.md)

Fleet MARL is a PyTorch research runtime for cooperative navigation. It follows a team decision from training through inference to the action a simulator accepts. The experiments use **POGEMA** for four-agent grid navigation and **Half Field Offense (HFO)** for identity, timing and motion on a continuous pitch.

![Same passing bay and initial positions. Masked QMIX clears the bay and finishes at tick 8. VDN repeats a loop.](docs/visuals/replay/paired.gif)

*One recorded encounter, seed 16, layout near_left. Frames show ticks 0–12 and the outcome at 24. The comparison below includes failures on all eight held-out layouts.*

## Results at a glance

| Study | Finding | What it tells us |
|---|---|---|
| [M1 · Runtime and recovery](docs/architecture.md) | A checkpoint at update 37 reproduced updates 38 and 39 and the final CPU state. | Check sample order and optimizer state before trusting a speed comparison. |
| [M2 · Simulator integrity](docs/hfo.md) | Sorting observations by distance created an apparent **20.61 m** jump in one cycle. | Track side and uniform number across observations. |
| [M3 · Cooperative learning](docs/mixing.md) | **65 vs 1** clean yields per 384 cases for QMIX vs VDN. Adding a learned state correction to the sum recovered **56**. | One seed reverses the remaining lead when omitted. The benefit of unequal mixing weights remains uncertain. |
| [M4 · Maneuver commitment](docs/limits.md) | Longer commitment improved clean completions from **120 to 149** in 1,152 interrupted trials. Both arms finished 360 teams. | A controller can improve how a team finishes without increasing arrivals. |
| [M5 · Inference under load](docs/limits.md) | At 768 synchronized clients, adaptive batching recorded **35.10 ms p95** yet missed **1,280 of 46,080** replies. | A percentile can hide deadline misses. Count them explicitly. |

The studies use distinct populations and clocks. The 40 ms target is a host-side budget for a 25 Hz loop. This release makes no hard real-time or physical safety claim.

## Try it in a minute

Run this from the repository root with Python 3.12. It uses the standard library and reads the included result tables.

```bash
python3.12 -I -B tools/check_preview.py
```

For an interactive replay, download the [named source ZIP](https://github.com/sami-mourad/fleet-marl/releases/download/v0.1.0/fleet-marl.zip), [verify its checksum](docs/preview.md) and open `results/mixing.html` or `results/hfo.html` locally. The same ZIP works with the [Colab notebooks](notebooks/README.md).

| If you want to… | Start here |
|---|---|
| Assess the engineering and research contribution | [Results and limitations](results/README.md) · [Grid-to-pitch transfer](docs/catalogue.md) |
| Run a local experiment | [Setup and smoke test](docs/preview.md) · [Train the comparison](docs/mixing-runbook.md) |
| Inspect the math and controls | [Recurrent Double-Q QMIX](docs/learning.md) · [Protocol index](docs/protocols.md) · [State correction](docs/mixing.md) |
| Follow the implementation | [Data flow](docs/architecture.md) · [Worker transport](fleetbench/transport.py) · [Recovery](fleetbench/online.py) · [CI](.github/workflows/ci.yml) |

## Why the simulator matters

![HFO observer 7 sees the nearest teammate change from player 11 to 8 between cycles 18 and 19.](docs/visuals/replay/crossing.gif)

A scripted crossing separates identity errors from command timing. In a different asynchronous experiment, all 12 intentionally delayed commands were accepted. Six **following** commands reached a player who was already busy. The [paired records](docs/hfo.md#evidence-and-verification) follow both successes and failures.

### What transferred from the grid?

A selector fitted to POGEMA demonstrations timed all 48 waits correctly after projecting HFO positions onto a lane. The route and yielding role were supplied. With passive waiting the moving player still entered too early in 37 cases. Braking and approach speed changed the outcome.

![A frozen decision layer achieved 11, 31 and 35 clean approaches per 48 trials with passive waiting, braking and speed feedback.](docs/visuals/catalogue/transfer.svg)

This is transfer of a decision component through a designed adapter. It does not establish end-to-end learning of continuous control. [Spatial attention, communication and HOLD](docs/catalogue.md) compare what local sensing and timed commitments contributed.

## How fast is fast enough?

In a paired Colab run, the wide learner at batch 32 took **240.08 ms on CPU and 75.09 ms on T4** at warm p95. Compact Progress at batch 16 favored CPU, **31.29 vs 43.01 ms**. These are optimizer updates. The separate dispatch probe below measured observation to returned action bytes on tiled worlds.

![Spatial dispatch at one world favored CPU. Larger batches favored the T4. The largest tested T4 batch was 4,096 worlds.](docs/visuals/catalogue/dispatch.svg)

A [closed-loop CPU comparison](docs/catalogue.md#a-deadline-in-the-loop) measured the full scheduled slot. Colab missed 15 of 20,736 deadlines despite a p99 of 9.69 ms. [Calibration and CUDA initialization](docs/calibration.md) explain the first-worker fix and its matched rerun.

## Reproduction and license

The [distribution guide](docs/distribution.md) distinguishes experiments you can retrain from follow-up results you can check from tables. The source includes five notebooks, test fixtures, offline viewers and the pinned HFO build recipe. It excludes trained actors, complete recordings and native binaries.

[MIT](LICENSE) covers the author's original software and accompanying software documentation. See [NOTICE](NOTICE.md) for the POGEMA and HFO licenses, [native patch terms](controls/hfo/NOTICE.md) and the scope of the evidence. Fleet MARL extends the replay controls from Repro-runtime.
