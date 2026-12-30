# Can adaptive replay respect a 40 ms budget?

![Five episode transports, shared slots and bounded credits](visuals/guides/transport.svg)

This follow-up measures **delivery age** from the driver's submission to acknowledgement of a verified, owned copy. It covers queueing, worker service, the synthetic sender delay, eligibility holdback and copying. It excludes the time to collect a trajectory, wait for dispatch or run the optimizer. The 40 ms threshold is an experimental budget for this segment of the training pipeline.

## Reproduce

Use the project's Linux CPU environment and a writable `/dev/shm`. One spawned process and the driver share a bounded slot pool. Use a fresh directory. On the recorded host the measurement used `taskset -c 12,14` before the first command to pin both processes. Pick available logical CPUs on another host or omit pinning.

```bash
python -B scripts/latency.py runs/latency
python -B scripts/latency.py runs/latency --verify
python -m pytest -q tests/test_latency.py
```

Before the first measured window the script writes `plan.json` and `run.json`. The verifier checks the manifest, rebuilds seeded POGEMA replay and replays the scheduler. It checks ordered work, each delivery's content, delay settings, acknowledgement clocks, telemetry, decisions and totals. Inspect `events.jsonl` for individual deliveries, `workers.json` for resource snapshots and `summary.json` for paired seed results. Any invalid delivery or failed admission interrupts the run. An incomplete run cannot pass verification.

## Controlled workload

Five seeds (41–45) each generate 64 frozen four-agent episodes. Every policy receives the same 32 ordered episodes per window. The driver randomizes policy order within each window and drains the pending calls before switching policies. Each trace starts from fresh controller state. A single local PS worker uses application-owned slots. K is episodes per delivery and Q is the maximum outstanding calls. The original hand rule can use Q up to 16. All policies reserve the same pool of 16 slots of eight episodes each.

Each row below gives **Mbit/s, sender ms, eligibility ms**. Run each condition for three consecutive windows. The reference reproduces the original 100 Mbit/s stress schedule. The new trace was fixed before measurement and excluded from calibration.

| Trace | Windows 1–3 | 4–6 | 7–9 | 10–12 |
| --- | --- | --- | --- | --- |
| Reference | 100, 1.5, 0 | 100, 0, 8 | 100, 11, 0 | 100, 0.5, 1.5 |
| Unseen changes | 400, 0, 9 | 85, 9, 1 | 220, 1, 6 | 96, 11, 0 |

Synthetic bandwidth B adds a worker sleep of `8 K D / (1000 B)` ms for D bytes per episode. Delay S adds to that sleep. The driver holds received work for H ms before accepting it. The IPC, copying and scheduling times are measured on the host. A real network could add shared bottlenecks, jitter, retransmissions and missing telemetry.

## Which information does each policy have?

- **fixed8** keeps K = 8, Q = 1. **fixed4** holds K = 4, Q = 1 as the conservative comparator.
- **rule** reuses the original [feedback rule](adaptation.md). It reacts to previous measurements.
- **announced** receives the current synthetic service conditions before submitting work. This tests how much timely capacity information could help.
- **stale** runs exactly the same admission logic with conditions one window late. Its initial hint is 85 Mbit/s, 12 ms sender delay and zero hold. A real scheduler needs a way to detect missing or stale signals.

The two guarded policies calibrate on two local windows per K at Q = 1, without injection. Let C(K) be the observed upper p95 in ms. For each K in {1, 2, 4, 8}, Q in {1, 2, 4} and n = 32 / K deliveries, calculate

```text
service = C(K) + S + 8 K D / (1000 B)
age estimate = Q × service + H + 4 ms
window estimate = max(n × service + H, (n / Q) × (service + H))
```

The extra 4 ms is a preselected jitter allowance. These estimates assume serial service and overlap of eligibility waits. They cannot guarantee a deadline. Reject estimated ages above 40 ms. Replace an infeasible incumbent immediately. Otherwise require a predicted saving greater than 5% twice in a row. A missed window triggers backoff in Q, then K, with a minimum-size fallback subject to admission.

## Decision rule

Every window must have p95 age at or below 40 ms. Use the upper observed quantile at index `ceil(0.95 × (n − 1))`. This equals the maximum for the short windows at K ≥ 2. Separately count every late delivery and affected episode, including late work in passing windows. Report all misses and the maximum even if the pooled p95 looks acceptable.

Throughput is checked episodes divided by combined decision, fetch, verification, telemetry and calibration time. Charge the entire calibration once per guarded policy, seed and trace. This conservative accounting assumes each deployment calibrates separately. Common corpus generation, process startup, an initial warm-up, experiment scheduling, file writes and offline verification are outside the timed region. Compare rates within seed. Five runs of two synthetic schedules support a pilot conclusion under these loads.

## Recorded CPU pilot

The announced controller was the only policy to meet the budget across both traces. Its worst delivery took 38.06 ms at 100 Mbit/s and 36.17 ms on the unseen changes. At 100 Mbit/s it processed 194.6 episodes/s after calibration, versus 188.8 for fixed4. The one reference miss for fixed4 reached 41.55 ms. The worker spent 31.77 ms in a requested 13.18 ms sleep. The logs do not identify the reason for the excess.

| Unseen trace | Checked episodes/s | Worst window p95, ms | Late deliveries | Failed windows |
| --- | ---: | ---: | ---: | ---: |
| Fixed K4 Q1 | 185.9 | 29.91 | 0 / 480 | 0 / 60 |
| Fixed K8 Q1 | 248.8 | 46.75 | 120 / 240 | 30 / 60 |
| Original rule | 223.0 | 106.06 | 45 / 328 | 12 / 60 |
| Announced | 198.2 | 36.17 | 0 / 416 | 0 / 60 |
| One window stale | 132.3 | 88.75 | 46 / 800 | 10 / 60 |

On the unseen trace the announced policy gained 6.65% in median paired throughput over fixed4. The five gains ranged from 5.68% to 7.74%. Both guarded policies were charged 641 ms of total calibration per trace across five seeds.

**Why a stale hint hurts.** At the start of window 4 the link fell from 400 to 85 Mbit/s. On seed 41 the stale controller kept K8 Q2. A single delivery accumulated 43.26 ms in queue and 40.58 ms in sender sleep before the final copy, reaching 88.75 ms. With current information the controller switched to K4 Q1 before dispatch on all five seeds. On seed 45 the earlier hand rule used K4 Q4. Its slowest delivery spent 78.26 ms in queue alone.

[Conservative admission](guard.md) measured the effect of stale estimates separately. The observed miss on Fixed4 illustrates why a passing p95 cannot guarantee a hard deadline.
