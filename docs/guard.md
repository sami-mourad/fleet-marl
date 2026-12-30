# A 40 ms replay budget with unknown load changes

![Five episode transports, shared slots and bounded credits](visuals/guides/transport.svg)

The [latency pilot](latency.md) exposed a failure when a scheduler learned of a capacity change one window late. This follow-up discards stale link estimates. It tests the decision a scheduler can make using only a declared range of conditions.

## Contract and proof boundary

One CPU worker reads frozen four-agent episodes into Linux shared slots. Define K as episodes per call, Q as concurrent credits and D = 41,184 bytes as the size of a recorded episode. Every window carries 32 ordered rows, and the driver drains every window before changing K or Q.

**Slot capacity is a hard bound.** The worker receives four slots, each sized for eight episodes. A slot receives a new generation only after the driver acknowledges the prior copy. At time zero there are no outstanding calls. A submission consumes one free credit and an acknowledgement returns one. Induction bounds outstanding calls by Q. Slot ownership is exclusive, giving

```text
active payload ≤ Q × K × D ≤ 4 × 8 × 41,184 = 1,317,888 bytes.
```

Verification checks actual pool size, call depth, slot index, generation increments, non-overlapping ownership intervals and window barriers. This bound covers the application-owned slot pool. Replay copies, output buffers, the Python runtime and OS scheduling require separate accounting.

**Latency admission is conditional.** Let B be synthetic link capacity in Mbit/s, S additional sender delay in ms and H the driver's eligibility delay in ms. The declared bounds are B ≥ 85, S ≤ 11 and H ≤ 9. Define C(K) as the larger of 2 ms and the upper p95 measured over two local calibration windows at Q = 1. Use a further 4 ms jitter allowance.

```text
estimated age ≤ Q × [C(K) + 11 + 8 K D / (1000 × 85)] + H_bound + 4 ms.
```

The expression increases with S and H and decreases with B. For a serial worker, a call waits behind at most Q − 1 earlier calls after submission. If each consumes at most the bracketed time, holdback fits H_bound, and the remaining host delay fits the 4 ms allowance, the expression bounds age through validated acknowledgement. The measured calibration percentile cannot prove a future service maximum. A general-purpose OS can also oversleep. The experiment counts violations of the model estimate separately from misses of the 40 ms target.

At the 2 ms floor with H_bound = 9, K4 Q1 would require 41.50 ms. Even K1 Q2 requires 46.75 ms. K2 Q1 estimates 33.75 ms. Larger calibration values only restrict admission further. If no candidate fits, the run stops. The guard uses the same two-proposal hysteresis and immediate backoff as the latency pilot.

## Reproduce and audit

Use the Linux CPU environment and a fresh path. The pilot pinned the driver and worker to logical CPUs 12 and 14 with `taskset -c 12,14`. Omit pinning or select available cores elsewhere.

```bash
python -B scripts/guard.py runs/guard
python -B scripts/guard.py runs/guard --verify
python -m pytest -q tests/test_guard.py
```

Seeds 51–55 use identical plans across four policies with randomized order per window. The eight new settings in `plan.json` include a simultaneous 85 Mbit/s, 11 ms sender and 9 ms driver stress condition. Link and sender effects are synthetic sleeps. The driver enforces the eligibility delay after receiving a result. These trials measure local CPU replay delivery, including actual scheduling and copy overhead.

- **fixed4** always uses four episodes and one credit.
- **unknown** reserves for the whole declared range in every window.
- **local** can read only the locally configured eligibility delay. It still reserves for the slowest link and largest sender delay.
- **oracle** is an idealized comparator with exact current injection settings.

Each guarded method pays full calibration time, including the worker's initial deliveries. Throughput includes decisions, verified fetching and telemetry. Common process setup, corpus creation, writing logs and offline verification are excluded. Report every delivery over 40 ms. Require the highest per-window p95 at or below 40 ms across all seeds. The upper observed p95 equals the maximum for windows with at most 16 deliveries.

## Measured trade-off

Each policy passed all 40 windows. The envelope controller selected K2 Q1 throughout. Knowing the driver's configured hold permitted three K4 windows per seed and improved throughput by about 9% over the unknown-load policy. Fixed K4 Q1 was fastest on this trace and had less than 2.1 ms of observed headroom. An exact hint supplies information to the same conservative heuristic. It does not optimize over all possible schedules.

| Controller | Episodes/s including calibration | Worst window p95 and maximum (ms) | Late deliveries | Peak active payload (bytes) |
| --- | ---: | ---: | ---: | ---: |
| Fixed K4 | 194.65 | 37.90 | 0 / 320 | 164,736 |
| Unknown | 127.54 | 33.61 | 0 / 640 | 82,368 |
| Local hold only | 138.93 | 33.66 | 0 / 520 | 164,736 |
| Exact conditions | 138.57 | 29.88 | 0 / 520 | 164,736 |

**A counterexample to an unconditional bound.** On seed 51 in window 6, local K4 Q1 took 33.66 ms against a 32.50 ms forecast. The worker's requested 24.64 ms sleep occupied 28.78 ms and post-service processing took another 4.35 ms. Even a passing window can exceed the admission model.

For the stated range, start at K2 Q1 when remote information is stale and local hold is unknown. Recheck admission after calibration. Use the local variant only if the driver controls that hold. Beyond the declared range, re-establish limits before admitting work. These results cover this runtime and simulated delays only.
