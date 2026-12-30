# Measuring the cost of delivering a team episode

![Five episode transports, shared slots and bounded credits](visuals/guides/transport.svg)

One driver owns the learner. Every round ends with a barrier. The first question is whether changing the transport leaves the ordered learner inputs and updates unchanged. After that gate, compare the time spent fetching batches and the time spent in the whole update.

## Reproduce the paired experiment

Run these commands from the repository root in a fresh Linux process with the Ray dependencies installed. Use a new directory for each experiment. The default CPU learner keeps the device fixed across all arms.

```bash
FLEET_TEST_RAY=1 python -m pytest -q tests/test_transport.py
python -m fleetbench bench runs/replay --arms L P PS R RS --workers 1 --k 4 --q 1 --replicates 5
python -m fleetbench verify runs/replay
python -m fleetbench live runs/live --arms L P PS R RS --workers 1 --k 4 --q 1 --replicates 5
python -m fleetbench verify runs/live
```

For a portable check, use `--arms L P`. Ray is imported only when requested. Run Colab commands via `!python -m fleetbench ...` so spawned workers can import the module. Reserve the machine while measuring. If `/dev/shm` is read-only or undersized, PS and RS fail admission. They never switch silently to disk.

| Arm | Producer | Return path |
|---|---|---|
| L | One in-process call | Ordinary NumPy array |
| P | Python spawn process per worker | Array over a duplex pipe |
| PS | Same spawn topology | Descriptor over the pipe, row data in a private tmpfs mapping |
| R | Serial Ray Core actor per worker | Native Ray return |
| RS | Same actor class and placement policy | Native descriptor, row data in a private tmpfs mapping |

The P and PS driver uses one I/O thread per worker so waiting on a full pipe cannot block the other workers. Queue depth includes calls waiting to use that pipe. R and RS run on one local Ray node. The benchmark requests one Ray CPU per actor, zero actor GPUs, one PyTorch compute thread per producer and a 128 MiB Ray object store. The benchmark disables usage reporting, checks loopback placement and refuses to adopt a running cluster. Actor methods have no retries or automatic restarts. Only trusted processes belong in this experiment. Model snapshots and pipe messages use Python serialization.

### What changes between trials

* **Frozen replay.** A validated corpus of 64 joint episodes is available to each worker. The no-op consumer checks the fetched rows and counts work. The learner consumer also runs the prescribed QMIX steps. Each draw contains eight complete episodes sampled with replacement. The default trial runs 120 draws, the first ten for warm-up.
* **Live rounds.** The driver publishes a CPU copy of the current actor once per round. Each worker confirms the weight hash before accepting work. Each request steps up to K worlds in a batched forward. The driver takes one learner step after receiving eight fresh episodes. Exploration decays with unique ticks. The default smoke trial uses five rounds including one warm-up. This design has no asynchronous policy lag.
* **Pairing.** Each seed fixes the work plan. The study shuffles arm order, and replay consumer order within an arm. Compare PS/P and RS/R within the same seed, learner device and hardware. The two pairs change different transports. The L arm is a serial reference. Multi-worker runs give L a single producer.
* **Acceptance.** A missing pair, changed ordered byte stream, different loss trace or different learner state fails the comparison. Replay also flips one actually consumed action after admission and checks that both loss and updated actor change. This detects an update path accidentally ignoring a returned batch. Live collection replays one episode per trial from its recorded seed and actions as a separate audit.

## Slot ownership and backpressure

A credit authorizes one outstanding delivery from a specific worker. With W workers, Q credits per worker, K rows per slot and D bytes per row, the shared pool reserves `W × Q × K × D` bytes. D is 41,184 for the default task. One worker, one credit and four episodes therefore need 164,736 bytes of application slots. The pool is sized for the configured maxima when the controller varies K and Q. Model weights, the frozen corpus, driver staging, process memory and Ray's store require additional capacity.

Before allocation, the driver checks Linux tmpfs availability and leaves the smaller of 64 MiB or 10% of mount capacity free. It reserves the payload using `posix_fallocate`. Workers open the same file before the driver unlinks the private directory entry. The mapping stays valid until the final process releases it. Native channels carry metadata separately.

1. The driver grants a worker one slot and the next generation for that slot. The producer rejects a stale generation, wrong worker, excess count or unexpected policy.
2. The driver drains ready results and checks the returned request, length, dtype, shape and payload digest. Frozen reads additionally match the original per-row hashes. Fresh rows undergo joint validation against the requested keys, policy version and training map.
3. Each delivery is copied into driver-owned output at its planned offset. A slot returns to the free list only after the copy and checks. The next grant for the same slot acknowledges the preceding generation. Credits never circulate across workers. Arrival order may vary while learner order stays fixed.
4. A failed round poisons the pool. The caller exits the context and discards partial work. The driver closes its pipes, stops remaining children, kills its Ray actors and releases mappings. The delivery deadline defaults to 60 seconds including queue time. Local calls execute synchronously and cannot interrupt a stuck native function. Use an external job timeout for that failure mode and for runtime startup.

## Reading the traces

`plans.json` carries the order, plans, corpus fingerprints and replay controls. Each line in `events.jsonl` covers a round. Its deliveries are in acknowledgement order. Their offsets index the planned IDs for that round. `comparison.json` gives run-level rates, timing tails, resource samples and paired rate ratios. A ratio above one favors the numerator. Intervals resample paired seeds, so more deliveries within one seed do not increase the count of independent trials.

| Field | Interpretation |
|---|---|
| `fetch_ms` | All deliveries, copies and receipt checks. Includes live policy preparation and publication. |
| `total_ms` | Fetch, batch accounting and any synchronized learner step. Excludes cold start, between-round logging and separate audits. |
| `age_ms` | Monotonic time from request submission through validated copy and credit release. |
| `queue_ms`, `service_ms` | Submission to producer start, then producer lookup or batched rollout. |
| `sender_sleep_ms`, `packing_ms` | Observed sender delay, then hashing and any explicit shared write. |
| `post_service_ms` | End of packing through validated copy, including return transport and any eligibility delay. |
| `driver_hold_ms`, `copy_check_ms` | Driver receipt to processing, then copy and validation. |
| `wait_ms` | Driver polling, retrieval and deliberate waiting accumulated since the previous acknowledgement. It can cover work for several deliveries. |
| `ray_return`, `ray_object_bytes` | Local Ray object-location metadata for the actual return. RS measures its descriptor here. Unavailable metadata stays unknown. |
| `timing`, `publish_ms` | Live forward and environment-step samples in nanoseconds. Snapshot publication is charged once on the first acknowledged delivery. |

Overlapping durations cannot be added to reconstruct elapsed time. Logical row sizes and Ray object sizes do not measure wire traffic. Worker RSS, PSS where available and cumulative CPU seconds are snapshots at pool boundaries. A replay pool spans both consumers. Ray spill counters are cumulative for the local cluster, so compare the start and end samples. If optional telemetry fails, the report marks the unavailable reading. The results describe this host and workload. A throughput gain alone says nothing about convergence.
