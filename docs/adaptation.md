# Does adaptive delivery repay its cost?

![Five episode transports, shared slots and bounded credits](visuals/guides/transport.svg)

The M1c experiment changes **K** complete episodes per delivery and **Q** pending deliveries per worker. Each controller must return the same ordered bytes before the driver credits a window. The experiment measures the cost of reading frozen replay, including verification. Worker count, simulator task and corpus stay fixed. There is no learner or changing policy version here. Learning progress, live policy lag and the time to fill a batch from fresh experience need separate measurements.

## Run and inspect

Use a new output directory for each invocation. Linux PS uses the application-owned slots in `/dev/shm`. Use `--arm P` for a pipe, or `--arm L --workers 1` for a single-process check.

```bash
python -m fleetbench tune runs/tune --arm PS --workers 1 --windows 3 --episodes 32 --seed 7 --age-ms 40 --slot-mib 16
python -m fleetbench verify runs/tune
```

The 40 ms age budget is an experimental threshold. A different budget changes the question. Repeat with a perturbed sender to see how the choice changes when bytes become more expensive.

```bash
python -m fleetbench tune runs/limited --arm PS --workers 1 --windows 3 --episodes 32 --seed 7 --age-ms 40 --slot-mib 16 --bandwidth-mbps 100
python -m fleetbench verify runs/limited
```

The optional **synthetic** bandwidth B in decimal Mbit/s adds a sleep of `8 K D / (1000 B)` ms per delivery at each worker, where D is bytes per episode. It applies throughout the run, including calibration. A 41,184-byte row adds about 3.29 ms at 100 Mbit/s. There is no real network, shared link, protocol overhead or packet-loss model. Keep this distinction when reporting results.

## E06 · Where does waiting move?

With a fixed payload and credit count, apply 0, 1, 3, 6 and 12 ms at two different points in randomized order. Sender sleep occupies the worker before publishing. Delayed eligibility holds an already received result at the driver and ties up its credit. Other calls can progress while eligibility is pending. The probe uses the largest admitted K up to 4, then the largest admitted Q up to 4 at that K. Compare `delay_sweep` in `comparison.json` to individual deliveries in `events.jsonl`.

- Age runs from submission to acknowledgement after the validated copy. It excludes time before the driver issues the call.
- Wait measures the driver's blocking time accumulated between successive acknowledgements. Use totals when the completion order changes. Several calls may be in flight during the same wait.
- The sender, queue, packing, driver hold and copy fields help locate delays. Overlapping durations cannot be summed across workers to recover wall time.

## E07 · When should the driver change K or Q?

**Admission.** The grid searches K in {1, 2, 4, 8} and Q in {1, 4, 16}. Episodes per window must be a multiple of eight. Drop combinations that cannot use all workers or the requested credit depth. Reserve room for a single pool at the maximum admitted K and Q. With W workers its payload is `W × max(Q) × max(K) × D` bytes. Prefer larger K at Q = 1 when memory constrains the pool. `grid.excluded` records every reason. This budget covers slot payload only. Process memory, the corpus, copies, OS pages and any Ray object store have separate costs. Without explicit slots the same reservation is a planning bound.

**Fixed.** Start all three policies at the largest admitted K and Q = 1. The fixed policy stays there. It amortizes call overhead without a queue of pending calls per worker.

**Rule.** From the preceding window, estimate worker service time U by subtracting queue and post-service time from age. Estimate Dₚ as median post-service time. Scale the measured compute and packing portion of U with candidate K, treating other worker overhead as fixed. For candidate service time U′, predict age as `Q U′ + Dₚ` and milliseconds per row as `max(U′, (U′ + Dₚ) / Q) / (W K)`. This simple model assumes sustained overlap. Contention, load changes and endpoint jitter can break it.

**Tuned.** Time every admitted candidate at three calibration profiles, with sender and eligibility delay pairs (0, 0), (4, 0) and (0, 4) in milliseconds. Find the profile closest in absolute worker and post-service time under the current setting. For each candidate use that profile's measured cost and p95 age. Charge positive excesses ΔU and ΔDₚ with the same overlap equations. This is an empirical search with one observation per cell. A separate diagnostic fits `age ≈ α + K D / β` to Q = 1 measurements at the first profile. It holds one K out of the fit and reports the prediction error. The effective β includes serialization, verification and copies. A nonphysical fit leaves β unset.

**Stability.** Reject candidates forecast to exceed the age budget. Switch only after two consecutive matching proposals and a predicted cost reduction above 5%, unless the incumbent itself fails the forecast. A measured tail violation immediately reduces Q by one step, then halves K if Q is already one. An empty feasible set falls back to (1, 1). Any continued violation at that minimum stays in the results. These controls react after a window and cannot guarantee the next deadline.

## Read the decision

After calibration, apply (1.5, 0), (0, 8), (11, 0) and (0.5, 1.5) ms, repeating each for `--windows` windows. Only previous measurements enter the controller. Each window randomizes the execution order across policies and fixed candidates. Each gets the same sample IDs, including intentional repeats if the window exceeds the corpus size. The hindsight winner is the fastest fixed configuration meeting the age budget across the entire trace. Its identity is unavailable to the controllers.

Read `policies` in `comparison.json` and check both conditions for `met_target`.

1. The **worst per-window p95** age is within budget. Each quantile uses the upper observed order statistic at index `ceil(p × (n − 1))`. For four deliveries the p95 is the maximum. A whole-run percentile may hide a failure when loads change.
2. Accepted episodes per total second at least match the fixed policy. Total time includes fetching, verifying, computing telemetry, making decisions and the full calibration sweep for the tuned policy. Calibration wall time includes recording its trials. Common startup, warm-up, E06, held-out log writes and runs of other policies are separate. The uncharged rate is a diagnostic only.

`decisions.jsonl` starts with admission and calibration inputs. Each subsequent row saves the observed window, previous state, forecasts, rejection reasons, proposal and next state. Verification replays the state transitions and checks the run manifest. This establishes reproducibility of decisions given telemetry. Host scheduling may change the next measured trace. A single trace is a pilot. Repeat independent runs before drawing a performance conclusion.
