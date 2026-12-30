# When do four agents finish together?

![A recurrent utility network acts locally while a joint critic trains on state](visuals/guides/learning.svg)

**A training-only distance signal rescued the short QMIX run.** The strongest learned configuration finished 102 of 300 four-agent evaluations on fresh starts. Plain QMIX finished zero under the same schedule. Training longer erased the improvement in every seed. The [collapse analysis](ablation.md) compares continuations from update 512.

[Explore the recorded trajectories offline](../results/explorer.html) · [Learning results](../results/screen.json) · [Runtime measurements](../results/systems.json) · [Run on Colab](systems.md)

All measurements below used one Linux CPU host. The [Colab calibration](calibration.md) reports later hardware measurements separately. The study uses a custom POGEMA shelf task with four agents, 9 × 9 cells, a radius-two view, five actions, simultaneous blocking and 24 decisions. An arriving agent retires. Agents share parameters and receive no messages. The mixer sees state during learning. At execution each agent receives only its partial view, previous executed action and recurrent state.

## First separate navigation from interference

The original three fitted policies reached 31 of 240 goals. Deleting the other robots while keeping the starts, targets and obstacles matched raised that to just 33. All four routes failed to finish together on every assignment even with no physical conflicts. Blocked moves hit static geometry 1,909 times and peers or contested destinations 362 times. The [matched route audit](team-diagnosis.md) therefore points to weak individual navigation as the first bottleneck.

**One fast arrival has little evidential value in isolation.** Five early successes began one move away. On the 100 validation scenarios, uniform actions achieved at least one arrival in 32 scenarios, 38 individual arrivals and no complete teams. A local goal-direction rule achieved 219 arrivals and 18 teams. Count eligible start distances, trajectory cost including failures and team completion. When reporting a short path, compare it with the obstacle-aware shortest distance from that exact start.

[QMIX](https://proceedings.mlr.press/v80/rashid18a.html) already trains a cooperative multi-agent policy. Its monotone mixer supports decentralized greedy choices. Four agents with five actions have 625 joint choices per tick, but action selection needs only four local maximizations. Exploration can still struggle to discover compatible sequences. A small change in individual arrival rates can translate into a large change in team completion. Shared routes and conflicts make independence an unreliable assumption.

## The learning screen

The [initial plan](probe-plan.md) reused seeds 7–9. Each row covers three fits on the same 100 validation scenarios. The first 20 had been examined before. Each fit used 500 training episodes, except the wave pair at 499. All three baseline learner digests matched the original CPU runs. An evaluation succeeds only when all four agents arrive.

| Change | Teams / 300 | Individuals / 1,200 |
|---|---:|---:|
| Original, ε decay over 10,000 fresh ticks | 0 | 131 |
| Shorter decay, 3,000 | 0 | 155 |
| Longer decay, 50,000 | 0 | 96 |
| Multiply arrival rewards by four | 1 | 297 |
| Distance potential during learning | 53 | 665 |
| Paper-inspired width, batch and rate together | 0 | 295 |
| One world per wave, 484 updates | 0 | 132 |
| Four worlds per wave, 484 updates | 0 | 142 |

For each agent take the shortest distance through static obstacles to its assigned goal, ignoring other agents. Retired agents contribute zero. Compute Φ as −0.5 times their mean over four slots. Add 0.99 Φ(next) − Φ(current) to each valid reward in a **training copy**. Keep the external timeout's final potential because the learner bootstraps there. A true success has zero terminal potential. Raw replay, validation rewards and the actor's inputs stay unchanged. This follows the [potential-based shaping construction](https://ai.stanford.edu/~ang/papers/shaping-icml99.pdf). Its telescoping identity does not imply stable learning under partial information, changing replay and neural approximation. The distance table uses privileged training geometry. The actor never receives the map or planned paths.

Shorter exploration alone did little. Reward scale helped individuals but rarely completed a team. Shaping produced 5, 44 and 4 team successes per 100, a large seed spread. The wider run took a median 132.5 s compared with 15.5 s for the original on a shared CPU. It changed multiple factors including prefill and the number of updates. Raw durations are descriptive. The four-world pair reduced median loop time from 16.9 to 12.8 s while changing behavior refresh cadence.

## Check on fresh training seeds

The [follow-up plan](extension-plan.md) fixed seeds 10–12, 16 complete episodes per replay draw, four environments per wave and 512 updates. Each run had 527 fresh episodes. The shaped fits collected 12,066–12,240 actual team ticks. Early success shortens the stream, so matching updates and episode counts does not match ticks exactly. The first screen and follow-up changed both settings and seeds. Compare policies **within** each design.

| Policy | Validation teams /300 | New-start teams /300 | New-start individuals /1,200 | Mean capped cost | Successful makespan |
|---|---:|---:|---:|---:|---:|
| Plain GRU | 0 | 0 | 142 | 87.73 | — |
| Shaped GRU | 89 | 102 | 862 | 54.74 | 15.56 |
| Shaping and wall attention | 17 | 16 | 557 | 69.26 | 15.38 |
| Shaping and wall plus peer attention | 34 | 26 | 638 | 67.20 | 17.19 |
| Plain GRU, 1,200 updates | 2 | 4 | 340 | 77.01 | 10.25 |
| Shaped GRU, 1,200 updates | 0 | 0 | 22 | 95.06 | — |

The final two columns use new starts. Cost sums active ticks, charging 24 for a failed agent. Makespan averages the last arrival tick only among successes. The 10.25 figure comes from four successes. Ranking by successful makespan alone would reward a model that fails on almost every start.

New starts 5000–5099 use an existing test geometry. They were evaluated once per frozen model after defining the follow-up. They are a secondary check on a familiar layout. Each training seed reuses those same 100 starts. There are three training replicates and 100 distinct scenarios. The shaped model finished 34, 25 and 43 teams. The local goal rule finished 10/100 and an independent full-map shortest-path rule finished 50/100. Against these rules the shaped model won/tied/lost 84/204/12 and 40/172/88 paired team outcomes respectively. The full-map planner has more information. The policies have room to improve on navigation and coordination.

**Why stop early?** At step 720, both tested exploration floors already had zero validation teams. Increasing ε from 0.05 to 0.30 after step 512 increased exploratory training arrivals yet reduced greedy performance. Fresh starts on the training layout deteriorated too. Most final actions still moved the robot. The entire uninterrupted seed-10 update sequence and final learner digest matched the resumed control. This narrows the explanations. Neither the tested exploration increase, restart drift in that run, nor validation geometry alone explains the result. The [collapse study](collapse.md) leaves moving value targets, replay composition and policy drift as hypotheses.

## What becomes a coordination problem?

On the same 100 validation assignments, the three frozen shaped fits now show a gap between shared and isolated worlds. Each row summarizes 300 evaluations of four routes. Isolation overlays four independent solo outcomes. It gives a counterfactual diagnostic, never a team achievement.

| Frozen actor at 512 | Visible teams | Hidden peers, same physics | All four independently | Visible / hidden / solo arrivals |
|---|---:|---:|---:|---:|
| Shaped GRU | 89 | 75 | 121 | 832 / 758 / 958 |
| Shaped spatial GRU | 34 | 32 | 41 | 650 / 628 / 745 |

In the first row the difference between 75 and 121 is consistent with physical interference when peers are hidden. Seeing peers recovered 14 net team completions. Those observations do not establish that agents exchanged plans or learned deliberate negotiation. The [passing-bay study](passing-bay.md) isolates cases that require yielding.

**Two kinds of spatial attention are a design choice.** One goal-conditioned query attends to walls and another to visible peers. The recurrent state already summarizes time. Against the wall-only branch, including peers yielded 17 paired team wins, 276 ties and 7 losses on the secondary set. One seed regressed. Neither architecture beat the plain shaped actor. The [shared spatial encoder](spatial.md) also runs with a bounded continuous velocity head on point inputs. This tests the interface only. The [HFO transfer study](catalogue.md) used a separate adapter over frozen decisions.

**Execution noise.** Replacing selected moves with waits on 5% of slots yielded 92, 102 and 96 validation teams across three common random tapes for the shaped actor, compared with 89 clean. The spatial actor got 29, 30 and 34 versus 34 clean. These are repeated perturbations of the same starts. Random waits may break some conflicts.

## Runtime decisions

* **Separate chunks.** An episode is 41,184 bytes. K controls complete episodes per delivery. Q bounds outstanding calls. Four-world collection affects the behavior snapshot cadence. Batch size changes sampled work per optimizer step. Sequence length determines recurrent context. Resetting the GRU every six ticks changed 10,631 of 26,679 frozen greedy decisions. Carrying state preserved all of them. Use complete unrolls here. [PyMARL's training loop](https://github.com/oxwhirl/pymarl/blob/master/src/run.py) samples episodes and trims padding.
* **Measure overlap.** The [parallel pipeline](pipeline.md) overlaps next-wave collection with the current learner step. Immutable behavior snapshots give the serial control the same lag. The first K4 pipeline missed the delivery p95 budget on three seeds. The later [balanced comparison](crossover.md) passed all 720 deliveries across 20 trials. K4 with overlap achieved 6,856 median team ticks/s and a 31.9% median paired gain over serial K4. K2 gave more delivery headroom. This is producer–learner pipeline parallelism on one host. Neural layers are never partitioned across GPUs.
* **Guard the right clock.** Frozen replay age, live rollout delivery, policy freshness and inference dispatch are separate measurements. The [adaptive replay trial](latency.md) with current synthetic load hints passed 120/120 windows. A one-window lag produced 46 late deliveries on the changing trace. With unknown load inside the declared range, [conservative admission](guard.md) measured 0/640 late deliveries at a throughput cost. A deadline miss remains possible. The slot memory limit has a deterministic accounting argument.
* **Measure deployment separately.** Across three 512-step snapshots the shaped actor took 0.135–0.343 ms p95 for one four-agent observation and the spatial actor 0.409–0.497 ms. All spatial fits passed at 512 tiled worlds, one failed at 1,024 and the remaining two failed at 2,048. The GRU passed through 4,096. Each size used 96 warm samples. The next larger batch after the first failure was never tested. Inputs tile 16 source worlds. These are CPU dispatch measurements on prepared arrays, including validation of finite outputs and a host action payload. They exclude observation production, queuing, field links and actuation.

## What the later studies established

The [retirement-aware estimator](retirement.md) recovered goal entry through the measured 2,400-update window. The [HFO probe](hfo.md) separated identity errors from action timing. The [results catalogue](catalogue.md) compares spatial attention, transfer and action deadlines on distinct workloads.
