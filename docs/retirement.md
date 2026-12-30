# Retirement-aware QMIX recovers after collapse

**The previous failure was reversible on this task.** All six original policies had zero team completions by update 1,200. After changing the central value estimate and resetting Adam at that point, the same actors recovered to **489/600** validation team completions by update 2,400. The unchanged controls stayed at zero. Six new training seeds using the estimator from initialization reached **529/600**. The actors still struggle with a single passing bay.

![Validation and conflict success on six fresh seeds](../results/retirement.svg)

[Step through a conflict](../results/conflicts.html) · [Validation and paired probes](../results/retirement.csv) · [Discounted return bounds](../results/return-window.csv) · [Shelf cases](../results/shelf.csv) · [Reproduce or audit](retirement-runbook.md)

## What was held fixed

The training problem is the [original progress-shaped run](ablation.md). Four agents on 9×9 POGEMA shelves have 24 ticks, local 5×5 observations and a shared recurrent actor. A robot retires upon arrival. The external clock truncates a continuing task. Complete team arrival ends it. Training still calls the original [reward implementation](../scripts/qmix_probe.py) and [learner update](../fleetbench/learner.py).

- The task pays the fraction of the original team newly arrived. Potential shaping adds γΦ(next) − Φ(now), with Φ equal to minus half the mean remaining static route length across all four slots. γ stays 0.99 in both terms of the backup.
- One-step Double-Q selects actions online and evaluates them with the delayed network. Every valid joint tick contributes the same Huber loss. Only true termination suppresses bootstrapping. Target copies remain 50 updates apart.
- Each update draws 16 complete episodes from a 256-episode FIFO. Four worlds collect each wave. Exploration, optimizer type, learning rate, gradient clipping, actor width, actions, observations and communications are unchanged. There are no scripted training actions, expert labels or execution overrides.

This study changes the critic's parameterization and, on the primary switches, resets the optimizer moments. The learning trajectory and gradients can change considerably. A different function approximator is a substantive change even when the return definition and loss stay fixed.

## Why the last move matters

In the old model, the learned value after a robot retired often dropped by more than the immediate arrival reward. The new [residual mixer](../scripts/retirement.py) starts with the discounted arrival value each live agent would obtain on a shortest path with no other robots in the way. It then learns a correction for joint behavior. The distance table already used in training for shaping stays on the training side.

Let dᵢ be the number of moves remaining, mᵢ indicate a live slot, A = 4, and M be the full original monotone mixer. Local action utilities u are centered by subtracting their own mean across five actions during replay.

```text
B(s)       = Σᵢ mᵢ γ^(dᵢ−1) / A
Q′(s,a)    = −Φ(s) + B(s) + 0.02 M(s,u(a),m)      while anyone remains active
Q′(s,a)    = 0                                    once all agents have retired
target     = r + γΦ(s′) − Φ(s) + γ (1 − terminal) Q′target(s′, argmax Qonline)
```

An adjacent goal pays immediately, so its exponent is zero. B is optimistic about route conflicts. The learned correction is unrestricted in sign and can exceed that estimate. This is a value prior, not a hard action rule or a clamp. The multiplier 0.02 came from exploratory CPU screening. It scales the learned component of both mixers, leaving γ untouched. Centering preserves the ranking of actions at a given history. The positive multiplier and action-independent prior preserve monotonicity in the chosen centered utilities. Retired utilities still have zero influence.

Substituting Q′ into the one-step error cancels the exact potential from both sides, including at truncation. At true termination the potential is zero. What remains compares B + 0.02 M against the original arrival reward plus the discounted next estimate of B + 0.02 M. The optimizer can therefore learn a timing and interaction correction to a known value scale. A distance-decreasing move still improves the prior over waiting even when no robot arrives. For one isolated slot with d > 1, that difference in the target is (1 − γ) γ^(d−1) / A.

In the one-step finish-versus-wait probe, three peers wait and the adjacent goal is free. Without the learned correction, the arithmetic is +0.37375 − 0.99 × 1.5/4 = **+0.0025**. That small margin explains why calibration matters. A learned correction or changed peer history can still reverse it. See the [independent arithmetic and gradient tests](../tests/test_retirement_math.py).

## Prevention, reversal and replication

| Live training | 512 | 1,200 | 2,400 | Range per 100 at 2,400 | Fresh starts on training map at 2,400 |
|---|---:|---:|---:|---:|---:|
| Original, seeds 10–15 | 184 | 0 | 0 | 0–0 | 0 |
| Switch at 512 | 184 | 475 | 505 | 80–90 | 566 |
| Switch after collapse at 1,200 | Same prefix | 0 | 489 | 72–87 | 574 |
| Original from scratch, seeds 16–21 | 187 | 0 | 0 | 0–0 | 0 |
| New mixer from scratch, seeds 16–21 | 315 | 484 | 529 | 86–90 | 568 |

Each cell counts all-four completions from six fits × the same 100 starts, except the range column. Fresh starts use a different 100 assignments on the training board. **There are six training replicates per comparison.** The three first rows share training history. The last two use six new paired seeds with the same validation board and starts. No secondary test data were used.

The late switch was an additional recovery check after seeing the primary results. It starts with the actual failed online and target networks, replay contents and sampler cursor. The intervention keeps all of those and resets Adam. For seeds 10 through 15, completions per 100 after 400 more updates were 76, 85, 86, 80, 77 and 76. At 2,400 they were 75, 84, 72, 84, 87 and 87. This is a bounded training window. Performance can dip even in successful runs.

### Did the optimized return improve?

Team success is stricter than the mean discounted arrival objective. To check the latter directly, replay each frozen actor for 100 validation starts and count arrivals on each tick. For observed discounted arrival fraction L, the remaining tail is bounded by γ²⁴ times the live fraction at tick 24. Each remaining robot can pay at most once. The lower bound assumes no later arrivals. The upper bound credits every remaining slot on the next tick. Adding the same initial potential offset for both policies preserves the ordering for the shaped return.

| Empirical mean continuing task return at 2,400 | Lower | Upper |
|---|---:|---:|
| Original, seeds 16–21 | 0.00193 | 0.78597 |
| New mixer, seeds 16–21 | **0.88819** | **0.92453** |
| Original, seeds 10–15 | 0.00201 | 0.78605 |
| Switch at 512 | 0.87254 | 0.92230 |
| Switch at 1,200 | 0.86894 | 0.92165 |

The observed rewards alone exceed the original policy's most optimistic remaining return, even comparing the weakest new-seed lower bound (0.8803) to the strongest original new-seed upper bound (0.7862). These are deterministic tail bounds on the chosen starts, independent of the learned value network. They do not measure statistical uncertainty or transfer to unseen maps.

## What actually helped?

All rows below branch from the same six original step-512 checkpoints. Across live runs, the scenario streams and sampled episode IDs match. Executed actions and episode lengths are free to differ. Results are at step 1,200.

| Change after 512 | Validation teams /600 | Greedy adjacent finishes /1,536 |
|---|---:|---:|
| Unchanged | 0 | 27 |
| Reset Adam alone | 0 | 35 |
| Reset, center and scale the learned mixer, no prior | 33 | 258 |
| Same setup with only −Φ | 334 | 1,535 |
| Add one undiscounted unit per live slot to −Φ, averaged over four | 20 | 1,503 |
| Discounted shortest-path prior, retain old Adam state | 165 | 849 |
| Discounted prior and reset, omit centering | 478 | 1,519 |
| Discounted prior, reset and center, primary variant | **475** | **1,531** |

**Retirement accounting alone is insufficient.** The live-count model took the final move in 1,503 of 1,536 probes but finished only 20 validation teams. Its prior assigns the same remaining credit to near and distant agents. Discounted distance carries information about every step. The 478 versus 475 comparison gives no convincing advantage to centering at this budget. Resetting Adam helps after the change of scale, yet cannot rescue the original model by itself. The study did not independently determine an optimal multiplier.

**An identical-input check** reused all 688 original ordered minibatches for each of seeds 10–12, including trajectories collected by the failing control. The new estimator recovered 133/300 teams versus 0/300 on the same inputs. Live collection with that estimator reached 234/300 for those seeds. The update change alone can improve behavior. Additional gains are consistent with a more useful stream of new experience.

**The paired diagnostic** compares the same 256 unobstructed starts per fit. On seeds 10–15, the original mean finish-minus-wait target was −0.30776 at 1,200. The primary switch reached +0.00199, with 263/1,536 targets still favoring wait. By 2,400 that number dropped to 106 and the mean gap reached +0.00324. Fresh fits had 33/1,536 negative gaps and chose the adjacent goal 1,522 times at 2,400. A target comparison is distinct from a five-way greedy choice, and these starts have no prior recurrent history.

## Where coordination breaks down

The [shelf challenge](shelf-challenge.md) selects ordinary validation assignments using exhaustive pair reachability, then requires a complete four-robot feasibility schedule. The [custom diagnostics](conflicts.md) isolate a crossing and a corridor with one passing bay. A search verifies necessity separately from each four-agent simulator replay. The witnesses solved all 80 cases without a blocked move. Only frozen local actors contribute to this table.

| Policy | Delay required, shelves /192 | Detour required, shelves /192 | Crossing /48 | Passing bay /48 |
|---|---:|---:|---:|---:|
| Original 512, seeds 10–15 | 43 | 30 | 23 | 1 |
| Previous immediate-reward control at 1,200¹ | 151 | 104 | 10 | 10 |
| Switch at 512, evaluated at 1,200 | 150 | 117 | 16 | 8 |
| Switch at 512, evaluated at 2,400 | 150 | 129 | 28 | 5 |
| From scratch at 2,400, seeds 16–21 | **167** | **145** | **34** | **8** |
| Original 2,400, seeds 16–21 | 0 | 0 | 0 | 0 |

¹ Archived actors trained under a different objective. They were evaluated only. At the matched 1,200 endpoint the new approach improves on the archived actors for mandatory shelf detours and crossings, with fewer successes on the passing bay. The final two rows use different seeds and a longer budget than the archived control.

The 192 evaluations repeat 32 chosen shelf assignments across six fits. Cases are selected for feasibility and a specific conflict, so these counts have no population-frequency interpretation. The 48 evaluations repeat eight orientations of one geometry per family. In the delay group waiting suffices, but a learned team can instead take a longer path. Each successful mandatory detour includes an actual distance increase by the designated pair. At 2,400 the new-seed actors completed the designated pair in 169/192 delay and 150/192 detour cases. The other two robots explain the gap to team success.

**Treat the passing bay as unresolved.** Every one of the 34 successful custom crossings and eight successful bay swaps in the new-seed cohort included a blocked pair move. Only ten successful crossings and zero successful bay swaps included an explicit pair wait. On shelves, 55 of 167 successful delay cases and 32 of 145 successful detour cases had no pair blocks. Success can follow repeated attempted moves. It cannot establish intent. In the [offline viewer](../results/conflicts.html), choose Pocket, 0°, seed 13, Anchor at 1,200. The team finishes after seven blocked pair moves. The scripted witness finishes without any.

## Interpretation

The estimator is an opt-in local reference. The training prior requires the correct static distance table for each training board. This implementation rejects live states from a different layout in the mixer. At execution, the actor uses its usual local interface. No central path table is shipped to it.

The earlier final-step collapse was repaired within the measured 2,400-update window. The [passing-bay comparison](passing-bay.md) measures a different question about coordination at a contested exit. These CPU experiments do not establish a 40 ms deployment bound.
