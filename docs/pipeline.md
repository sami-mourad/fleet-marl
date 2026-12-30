# Overlapping collection and learning

![Five episode transports, shared slots and bounded credits](visuals/guides/transport.svg)

**Does a second stage make the learner finish earlier when the work is identical?** With four worlds per delivery, overlap with two collector processes increased median paired throughput by 40%. Overlap inside a single process reduced it by 25%. Both asynchronous schedules exceeded the 40 ms p95 delivery budget for every seed. **A second CPU run with two worlds per delivery met that budget on all three seeds.**

## Reproduce

Run from the repository root with the standard project dependencies. The two-worker comparison requires writable Linux `/dev/shm`. Ray is unnecessary. Use a new output directory each time.

```bash
python scripts/pipeline.py runs/pipeline --waves 12 --seeds 7 8 9
python -m fleetbench verify runs/pipeline
```

For a short CUDA smoke check, use a GPU worker with the matching Torch build.

```bash
python scripts/pipeline.py runs/pipeline-gpu --device cuda --waves 6 --seeds 7
python -m fleetbench verify runs/pipeline-gpu
```

Add `--local-only` to omit both multiprocessing modes on a host without shared memory. This benchmark supports CPU and one CUDA learner. The simulator and inference actors stay on CPU. CUDA updates synchronize before the end timestamp. The timings below use a CPU learner. See [the separate T4 study](catalogue.md) for hosted measurements.

## What the benchmark holds fixed

Every wave delivers eight complete joint POGEMA episodes to one recurrent QMIX update. The learner consumes those eight rows directly. Each seed fixes initial weights, episode keys and exploration streams. Epsilon decays with unique accepted team ticks. All modes use the same deliberate one-update delay after the first wave.

| Wave | Snapshot used | Update consumes | Overlapped work |
|---|---:|---|---|
| 0 | 0 | Episodes 0–7 | Collect 8–15 under snapshot 0 |
| 1 | 0 | Episodes 8–15 | Collect 16–23 under snapshot 1 |
| 2 | 1 | Episodes 16–23 | Collect 24–31 under snapshot 2 |

Before update i, the main thread deep-copies the actor to an independent, frozen CPU snapshot for wave i+1. In the serial schedule, it defers submission until update i finishes. In the asynchronous schedule, it submits the future immediately and starts update i. There is one outstanding future at most. The last update drains the pipeline without launching another collection. This is a two-stage training pipeline. The neural network stays intact on one learner device.

The producer validates joint records, resequences completed deliveries and returns owned copies. A single writer updates weights. Each trial records its actual ordered sample hashes, behavior policy hashes, epsilon, losses, counts, initial state and final state including Adam and the target network. The comparison fails if any mode changes that work for a seed. This test cannot estimate the learning cost of the imposed delay. That requires a separate fresh-policy experiment.

## First run with four worlds per delivery

Each trial used 12 waves with one PyTorch compute thread per process. Modes were shuffled within seeds 7, 8 and 9. The timed region includes freezing snapshots, publication, rollout, delivery checks, synchronized updates, per-wave hashing, fill and drain. Process setup, a discarded warm-up per transport, final model hashing and log writing fall outside that region. Cold startup is recorded separately in `pipeline.json`. The CPU pilot completed 15 trials and matched the learner work within all three seeds.

| Mode | Collection | Median ticks/s | Delivery p95 in ms, seeds 7 / 8 / 9 | Deliveries over 40 ms |
|---|---|---:|---|---:|
| `scalar` | Local, one world per delivery | 1,516 | 18.07 / 17.93 / 17.80 | 0 / 288 |
| `vector` | Local, four worlds per delivery | 2,567 | 39.15 / 38.37 / 36.17 | 3 / 72 |
| `vector_async` | Local, four worlds, overlapped | 1,922 | 61.73 / 67.48 / 55.68 | 48 / 72 |
| `parallel` | Two PS workers, four worlds each | 2,845 | 101.90 / 60.27 / 36.55 | 24 / 72 |
| `parallel_async` | Two PS workers, overlapped | 3,994 | 44.19 / 45.87 / 44.13 | 18 / 72 |

The vectorized actor batches worlds and agents in one recurrent forward per tick. The simulator still steps individual worlds. Grouping four worlds also reduces deliveries from eight to two per wave, so the 1.76× median paired gain over scalar includes amortized delivery overhead. PS uses two spawned processes with one private shared slot each. Both PS schedules use the same placement and batch shape.

Compute a speed ratio inside each seed before taking its median. The three PS asynchronous-to-serial ratios were 1.40, 1.43 and 1.10. The local ratios were 0.75, 0.72 and 0.75. The pilot measured scheduling effects under this machine's load. It cannot separate CPU contention, Python scheduling and memory traffic or establish a general speedup.

### Read time and age separately

* **Overlap** is the intersection of collection i+1 and update i, measured with monotonic timestamps. Collection spans policy publication through verified receipt. All 11 possible intersections were positive in each asynchronous trial. The PS pipeline overlapped 95.1%, 91.4% and 89.9% of total update wall time. Local overlap exceeded 95% in each trial and still lost throughput. These intervals measure concurrent stages, including waits. They cannot show simultaneous kernel execution.
* **Delivery age** runs from submitting one delivery through copying, validating and releasing it. It includes live simulation. The 40 ms threshold is an experimental guardrail. It applies to each trial's p95 separately. It is stricter in practice than a frozen-read comparison because collection now runs inside the interval.
* **Policy age** runs from the completed behavior snapshot to the start of its consuming update. The PS pipeline measured p95 values of 53.18, 57.38 and 53.98 ms. Version lag remained at most one update.

At four worlds per delivery, serial local batching was the fastest tested option meeting the p95 rule in all three seeds. It still had three individual misses. Inspect `events.jsonl` for individual timestamps, batch identities and worker timings.

## Follow-up with two worlds per delivery

After observing the first failure, we reduced each batched delivery to two complete episodes. The two PS workers keep one credit each. Four deliveries still feed a single eight-episode update. The preallocated slots and discarded warm-up retain their original size. The five modes, wave order, seeds, delayed snapshots and learner work match the first study. The work records, including final model and optimizer digests, matched across both runs.

```bash
python scripts/pipeline_size.py runs/pipeline-small --k 2 --waves 12 --seeds 7 8 9
python -m fleetbench verify runs/pipeline-small
```

For a short GPU check, use `--device cuda --waves 6 --seeds 7` with the same script and a fresh output directory.

| Mode | Median ticks/s | Delivery p95 in ms, seeds 7 / 8 / 9 | Deliveries over 40 ms |
|---|---:|---|---:|
| Scalar | 2,084 | 11.02 / 11.83 / 13.03 | 0 / 288 |
| Local batched | 2,730 | 17.04 / 17.13 / 15.06 | 0 / 144 |
| Local batched with overlap | 2,499 | 24.44 / 23.27 / 24.37 | 0 / 144 |
| Two PS workers | 4,461 | 22.19 / 16.16 / 16.00 | 0 / 144 |
| Two PS workers with overlap | 5,130 | 19.71 / 15.10 / 17.41 | 0 / 144 |

The PS pipeline overlapped 93.2%, 92.5% and 91.9% of learner wall time. Its three throughput ratios against serial PS were 0.9999, 1.2730 and 1.1433. One seed was effectively tied. The local overlap ratio was 0.91 at the median.

**Two worlds per delivery.** This was a follow-up on the same seeds. Conditions changed between measurement blocks, as the unchanged scalar control rose from 1,516 to 2,084 ticks/s. The second run demonstrates a feasible operating point. The [crossover experiment](crossover.md) alternated delivery sizes within the same blocks. Zero observed misses in this short run cannot guarantee a deadline.
