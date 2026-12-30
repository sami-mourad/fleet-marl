# Live PS crossover under a 40 ms delivery budget

![Five episode transports, shared slots and bounded credits](visuals/guides/transport.svg)

**On this CPU run, four worlds per delivery with overlap produced the highest throughput.** It beat two worlds with overlap in each of five new seeds, with a median paired gain of 27.9%. Both sizes passed the delivery-age gate. K2 retained more headroom on that clock. The [earlier separate timing blocks](pipeline.md) included K4 misses, so neither outcome establishes a production deadline.

## Why run a crossover?

Changing host load confounded the earlier comparison between K2 and K4. Here every seed runs all four combinations of delivery size and overlap in the same pool. The first four seeds use a randomized Williams design. Every combination occupies each position once and immediately precedes every other combination once. The fifth seed starts a second randomized block. This balances ordering effects within the complete block. Load may still change during a trial.

Two spawned workers use one credit each and fixed capacity for four complete episodes per slot. The pool reserves 329,472 bytes for both payloads. One executor thread submits collection. K2 requires four deliveries per wave, K4 requires two. Each wave still consumes eight fresh joint POGEMA episodes and performs one recurrent QMIX update. All 20 trials had 12 waves and 2,304 accepted team ticks.

The driver freezes the next behavior snapshot before the current update in both schedules. The serial schedule submits after the update. The overlapped schedule submits immediately. Policy version lag is zero on the first wave and one thereafter. Each seed matched initial and final learner state, update and tick counts, ordered sample and policy hashes, exploration probabilities and loss traces across all four combinations.

## Measurements

| K and schedule | Median ticks/s | Worst seed p95, ms | Maximum, ms | Deliveries over 40 ms | Median update overlap |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2 serial | 4,388 | 17.22 | 22.66 | 0 / 240 | 0% |
| 2 overlapped | 5,418 | 19.36 | 21.66 | 0 / 240 | 92.4% |
| 4 serial | 5,139 | 26.10 | 27.35 | 0 / 120 | 0% |
| 4 overlapped | 6,856 | 24.50 | 25.53 | 0 / 120 | 92.4% |

Delivery age runs from submission through verified copying and acknowledgement, including simulation. Each cell below shows **team ticks/s and delivery p95 in ms**. The gate uses each trial's interpolated p95 separately. All 720 observed deliveries finished within 40 ms.

| Seed | K2 serial | K2 overlapped | K4 serial | K4 overlapped |
| ---: | ---: | ---: | ---: | ---: |
| 13 | 4,360 / 15.74 | 4,667 / 19.36 | 5,136 / 23.72 | 6,712 / 24.50 |
| 14 | 4,404 / 15.75 | 5,350 / 15.72 | 5,053 / 24.51 | 6,914 / 23.17 |
| 15 | 4,364 / 17.22 | 5,554 / 15.81 | 5,139 / 26.10 | 6,817 / 23.56 |
| 16 | 4,466 / 15.55 | 5,632 / 15.29 | 5,336 / 22.93 | 6,856 / 23.27 |
| 17 | 4,388 / 16.18 | 5,418 / 16.41 | 5,256 / 23.58 | 6,931 / 23.14 |

Overlap increased throughput in every seed at both sizes. Dividing rates within each seed first, the median gain was 23.5% for K2 and 31.9% for K4. Larger deliveries amortize calls and change the size of inference batches together. This experiment estimates their combined effect.

**Policy age uses a different clock.** From snapshot completion to the start of the consuming update, K2 overlap reached a p95 of 64.93 ms on seed 13. K4 overlap's worst policy p95 was 29.29 ms. A delivery can finish early while the learner still waits for the rest of the wave. Any policy freshness limit needs a separate gate.

## Reproduce

Use a fresh directory and a writable Linux `/dev/shm`. The reference run used CPU, one Torch compute thread per process, one shared pool and one executor for all seeds. The script also accepts a CUDA learner. Accelerator results require separate measurement.

```bash
python -B scripts/crossover.py runs/crossover --device cpu --seeds 13 14 15 16 17 --waves 12
python -B scripts/crossover.py runs/crossover --verify
python -m pytest -q tests/test_crossover.py
```

For a short GPU smoke check use `python -B scripts/crossover.py runs/cross-gpu --device cuda --seeds 7 --waves 6`. One seed is sufficient to exercise the work checks.

The timed region includes pipeline fill, behavior snapshots, publication, collection, delivery checks, synchronized updates, per-wave hashing and drain. Pool startup, discarded warm-up at both sizes, learner construction, final hashing and log writes are separate. Inspect `run.json` for the schedule and machine, `events.jsonl` for wave and delivery records, `trials.json` for cold costs and work hashes, and `summary.json` for paired ratios. The verifier checks the manifest and recomputes order, hashes from logged wave fields, age statistics, rate arithmetic and paired comparisons.
