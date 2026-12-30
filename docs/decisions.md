# What the first milestone established

![Five episode transports, shared slots and bounded credits](visuals/guides/transport.svg)

**Scope.** This pilot used the CPU runner as its reference and measured both shared-memory implementations. Automatic tuning was opt-in. See [the separate hosted calibration](calibration.md) for T4 results.

[Offline measurements](../results/diagnostics.html) · [Per-seed ratios](../results/measurements.json) · [Reproduction commands](reproduce.md)

## M0 · Preserve the controls

The three scalar replay tests, five aligned team replay tests and seven original environment tests passed. The refactored batched collector reproduced all three original episode hashes and all 60 teacher diagnostic records on validation seeds 1000–1019. The privileged breadth-first teacher finished 33/60 scenarios, with 181/240 individual arrivals. Every failure ended with at least four unchanged joint states. See [episodes](../results/m0/scripted.json) and [stationary tails](../results/m0/teacher_diagnostic.json).

**Engineering review.** The simulator subset is pinned. A row carries the ordered team, previous decisions recoverable from the sequence, true last frame, living agents, arrivals, terminal and time-limit flags. Ingestion rejects wrong maps, invalid motion, nonfinite data, duplicate IDs, nonzero padding and inconsistent messages. A sampled audit reruns the simulator from seed and executed actions. Byte agreement cannot establish that every legal observation is semantically correct without that independent check.

**Scientific review.** A teacher that ignores other agents can stall. A stationary suffix is a symptom. Establishing infeasibility requires a separate joint planning check. The open board is a smoke task with no geometry change. The layouts have different free cells, so these numbers do not rank their intrinsic difficulty.

## M1a · Learn and restart

For each 120-update run, seed 7 trained a fresh policy. Validation uses starts 1000–1019. Final testing uses 2000–2019. The solo task keeps the open board. The team task moves the shelf cross aisle.

| Task | Training ticks | Validation all arrived, greedy / random | Test all arrived, greedy / random | Test individuals, greedy / random |
|---|---:|---:|---:|---:|
| Solo | 3,009 | 4/20 · 2/20 | 1/20 · 4/20 | 1/20 · 4/20 |
| Four agents | 3,240 | 0/20 · 0/20 | 0/20 · 0/20 | 5/80 · 7/80 |

**Engineering review.** The drained CPU checkpoint after update 37 reproduced all 83 subsequent updates. The first resumed draw selected episodes `45 32 23 16 2 30 33 15`. The complete state hash includes model, target, optimizer, replay, scheduler and sampler state. A lost worker aborts the current round. Mid-flight recovery and multiple machines are outside this checkpoint contract.

**Scientific review.** The small pilot failed the held-out comparison. To test whether the learner could improve on the easier task, a subsequent [validation-only plan](validation-plan.md) locked the same model and a 12,000-tick target. The final complete episode can overshoot that target. Seed 7 overlaps the pilot. No further test scores were used.

| Seed | Solo ticks / updates | Solo completed | Team ticks / updates | Team completed | Individual team arrivals |
|---:|---:|---:|---:|---:|---:|
| 7 | 12,007 / 616 | 13/20 | 12,000 / 485 | 0/20 | 7/80 |
| 8 | 12,003 / 562 | 11/20 | 12,000 / 485 | 0/20 | 17/80 |
| 9 | 12,004 / 552 | 8/20 | 12,000 / 485 | 0/20 | 7/80 |
| Matched random | — | 2/20 | — | 0/20 | 8/80 |

The solo fits passed the development threshold of two extra completions in each fit. The team fits failed it. Team size, geometry, reward sparsity and optimizer counts all changed between tasks.

**Exploratory layout control.** Running the two missing task combinations at the same tick budget gave the following validation outcomes in seed order. A solo agent on shelves completed 6, 3 and 3 of 20 scenarios, versus 1 for random. Four agents on the open board completed zero in every fit. They achieved 15, 20 and 15 individual arrivals out of 80, versus 14 for random. Removing shelves alone was insufficient. Sparse reward, individual navigation quality and compounding errors remain plausible explanations. The evidence does not isolate a coordination mechanism. A new generalization claim needs new untouched scenarios.

## M1b · Compare the same work

Single WSL2 Linux host, Intel Core i7-13620H, 16 logical CPUs visible, Torch 2.16.0+cpu, Ray 2.61.0. One worker, one learner, one Torch thread per process, eight episodes per update, four episodes per delivery, one credit. The runtime comparisons use seeds 7–11. Warm-up rounds count toward work equality. They are excluded from steady rates.

| Work | PS / P paired median [95%] | RS / R paired median [95%] |
|---|---:|---:|
| Replay, checked episodes/s | 1.150 [0.973, 1.177] | 1.588 [1.263, 2.140] |
| Replay, updates/s | 0.894 [0.825, 1.155] | 1.146 [0.796, 1.263] |
| Live, unique ticks/s | 1.035 [0.753, 1.245] | 1.080 [0.719, 1.550] |

**Engineering review.** All 50 frozen trials and 25 live trials passed their work comparisons. All 25 action perturbations changed the loss and updated actor. For example, in seed 7 the first sample was episode 7. Changing tick zero, agent zero from action 1 to 2 moved the first Huber loss from 0.3965864 to 0.3970281. The native Ray path reported object-store returns for all 2,400 frozen and 50 live deliveries. The slot path reported inline descriptors for the same counts. No store spills were observed. The optional return-path instrumentation is timed. CPU, PSS and store counters span pool lifetimes, including the replay controls and both consumers.

**Scientific review.** Paired intervals resample five seed blocks 10,000 times. They are exploratory and sensitive to host scheduling. Only the frozen Ray replay-only contrast consistently favored shared slots. Adding updates or live simulation produced reversals. A live trial takes one optimizer step per eight new episodes. The dedicated training run replays eight resident episodes after each new episode beyond warm-up. Neither throughput experiment estimates learning time to a target.

## M1c · Test adaptive delivery under changing load

All three controllers faced the same 12 windows of 32 checked episodes on PS in each trace. The guardrail was the worst window's p95 submission-to-acknowledgment age, capped at 40 ms. Rate includes calibration and decision cost.

| Load | Policy | Episodes/s | Worst p95 | Calibration |
|---|---|---:|---:|---:|
| Delays only | Fixed | 944.5 | 14.6 ms | — |
| Delays only | Rule | 1,201.6 | 52.3 ms | — |
| Delays only | Search | 213.3 | 54.3 ms | 1.485 s |
| Delays + simulated 100 Mbit/s | Fixed | 225.0 | 41.6 ms | — |
| Delays + simulated 100 Mbit/s | Rule | 217.5 | 42.0 ms | — |
| Delays + simulated 100 Mbit/s | Search | 57.5 | 41.1 ms | 4.846 s |

**Engineering review.** All 48 decisions replayed from recorded telemetry. Increasing credits hid an 8 ms driver hold. When load switched to an 11 ms serial sender delay, those credits queued behind the slow producer. Backoff took effect in the following window. The rule's aggregate p95 of 26.0 ms concealed its 52.3 ms worst window. With the synthetic bandwidth limit even the default breached 40 ms. The best feasible fixed choice in hindsight moved from K=8, Q=1 to K=4, Q=1. The latter delivered 187.8 episodes/s at a worst p95 of 26.5 ms. There is no universal safe default.

**Scientific review.** Without charging calibration, search reached 1,216.4 episodes/s in the first trace. After charging it, search failed both gates. One trace per condition cannot establish stability. Synthetic sender pacing models a payload cost. It says nothing about measured network speed. The controller adapts delivery size and credits. Worker count is fixed per experiment. In live collection the number of environments per request follows its size. Learner minibatches and policy cadence stay fixed.

## Evidence boundaries

These single-host measurements cover simulation and controlled delays. The [admission tests](guard.md) and [later service measurements](catalogue.md) use different workloads and clocks. None establishes a physical control guarantee.
