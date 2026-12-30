# Why shaped QMIX loses the final move

**The strongest explanation is a distorted estimate of future team value when an agent finishes.** The arrival reward is positive. The learned target subtracts even more through its estimate of what happens next. Continued training teaches the actor to avoid the last move. The problem appears before update 512 in a controlled comparison, while the policy can still finish many routes. The checkpoint is a useful reference, not a sharp change point.

![Learning curves and the finish-minus-wait comparison](../results/collapse.svg)

[Per-seed curves](../results/ablation.csv) · [Aggregates and paired comparisons](../results/ablation.json) · [Replay the study](ablation-runbook.md) · [Route-level analysis](route-drift.md)

## What did the robot actually do?

On the original three seeds, **805 of 1,200 routes still reached a decision one move from the goal at update 1,200**. Only 26 arrived. At update 512 the corresponding counts were 874 and 832. Initial moves toward the goal stayed similar, 826 versus 843. Across all adjacent decision opportunities the fraction of goal attempts fell from 943/1,555 to 26/3,863. Every one of the late policy's 26 attempts succeeded.

An execution-only check changed the proposed move only when the local observation put the assigned goal in an adjacent cell. It left recurrent inputs, peer blocking and retirement intact. Late team completions went from **0 to 86 of 300** and arrivals from **26 to 809 of 1,200**. This hybrid control identifies a reversible symptom. It does not repair the learned weights. At 512, the same rule improved 18 team outcomes and harmed two.

## Compare finishing with waiting

Use the first 256 eligible scenarios starting at seed 7000 on the training layout. In each scenario choose the first robot whose goal is one move away. Run the real simulator twice from the same initial state. The three other robots wait. The chosen robot either enters its unoccupied goal and retires, or waits and remains active. No move is blocked. Keep the real next observation and bootstrap the one-step external cutoff. Both alternatives have identical initial local observations and empty recurrent histories. Subsequent actions use the original Double-Q selection and evaluation.

For any quantity X, let ΔX mean its value after choosing finish minus its value after choosing wait. The shaped reward is the mean arrival indicator plus 0.99 Φ(next) − Φ(now), where Φ = −0.5 times the mean remaining static path distance across four slots. Retired agents contribute zero distance. Closing the last cell increases Φ by 0.125. The training target therefore has the following gap.

```text
Δimmediate = 1/4 + 0.99 × 0.125 = +0.37375
Δtarget    = Δimmediate + 0.99 × Δestimated future team value
```

| Paired means or counts | Update 512 | Update 1,200 |
|---|---:|---:|
| Immediate advantage of finishing | +0.37375 | +0.37375 |
| Discounted continuation difference | −0.45213 | −0.68151 |
| Target difference | −0.07838 | −0.30776 |
| Target ranks wait above finish | 1,310 / 1,536 | 1,534 / 1,536 |
| Online mixed estimate, finish minus wait | +0.08868 | −0.05287 |
| Actor chooses goal among five actions | 906 / 1,536 | 27 / 1,536 |

The comparison covers six fits of the same 256 starts. It distinguishes the training label, the current estimate and the actual greedy action. At 512 the average **label** already points away from finishing while the **actor** still prefers it to waiting on average. All six fits have a negative average target gap by 1,200. These values are model predictions. The action pair is diagnostic, with peers held still for one step. It cannot establish the true return of every possible coordination strategy.

**Where the gap enters the mixer.** The [implementation](../fleetbench/learner.py) multiplies local utilities by the active-agent mask. Its mixing weights, biases and state value also depend on positions and active flags. We evaluated all eight input combinations formed from the two next states. Starting from wait, replace the external mask, the full state and surviving agents' utilities in each of six orders, then average each input's marginal change. The focal agent keeps its wait utility until masked. The following terms add to the measured continuation gap.

| Source of discounted gap | 512 | 1,200 |
|---|---:|---:|
| Removing the finishing agent's contribution | −0.31362 | −0.45592 |
| Changing state input to the mixer | −0.13772 | −0.23376 |
| Changing surviving peers' utilities | −0.00079 | +0.00817 |

These mixed inputs are software interventions and can fall outside valid simulator states. The breakdown locates sensitivity in this implementation. It does not prove a masking bug or imply that retired agents should remain active. Centering each agent's five utility values before both mixers preserved greedy ordering at fixed weights but changed training gradients. Trained from scratch, it reached 268/600 at 512 and still fell to 0/600 at 1,200. The utility offset alone is insufficient to explain the instability.

## Three competing explanations

**Replay turnover is unnecessary for collapse.** High-exploration episodes left the 256-row ring around updates 640–644. The full checkpoint pool disappeared by 768. Yet learning exclusively on the saved pool also collapsed. Retaining every new episode alongside that pool and collecting fresh experience with a fixed 512 actor also failed. Replay affects severity and feedback, but eviction alone cannot explain these outcomes.

**Target refresh matters, but changing cadence was unreliable.** In the table, 300 evaluations means three training seeds × the same 100 greedy starts. Each comparison runs 688 more optimizer steps from update 512. Learner batch 16, four-world behavior waves, exploration 0.05, full episode unrolls and the validation protocol stay fixed. The held target comes from step 500. The online network continues to select Double-Q actions.

| Continuation | Teams at 720 | Teams at 1,200 | Arrivals at 1,200 /1,200 |
|---|---:|---:|---:|
| Original hard copy every 50 | 0 | 0 | 26 |
| Fixed replay, moving target | 0 | 0 | 0 |
| Keep all old and new rows, uniform sampling | 0 | 0 | 2 |
| Fixed collector, live FIFO | 0 | 0 | 0 |
| Copy every 10 | 0 | 0 | 0 |
| Copy every 200 | 5 | 3 | 252 |
| Smooth update, coefficient 2/51 | 0 | 0 | 1 |
| Hold target, live collection | 28 | 35 | 440 |
| Hold target, recorded control data | 30 | 34 | 358 |
| Fixed replay and held target | 6 | 1 | 209 |
| Clip target bootstrap to feasible shaped bounds | 0 | 0 | 189 |

Of 35 late successes with a held target and live rollout, 34 came from seed 11. In the matched recorded-data comparison, all 34 came from that seed. Copying targets faster accelerated deterioration. Holding both replay and delayed weights still permits overfitting, changes to the online greedy actions and evolving Adam state. The feasibility clip constrains each value separately, which does not ensure that the difference between actions has the correct sign.

**Potential shaping helps early and interacts with bootstrapping.** The implementation uses the correct discounted potential difference, zero potential at true termination and continued value at external timeouts. Its discounted shaping sum telescopes. This identity alone cannot control neural approximation or extrapolation errors. Switching shaping off at 512 changes the scale convention under a trained critic and produced zero final teams. To control for that discontinuity, we trained four scales from initialization.

| Potential multiplier throughout training | 512 teams /300 | 720 | 1,200 | Final individual arrivals /1,200 |
|---|---:|---:|---:|---:|
| 0 | 0 | 0 | 2 | 349 |
| 0.5 | 51 | 73 | 0 | 102 |
| 1 | 89 | 0 | 0 | 26 |
| 2 | 17 | 0 | 0 | 7 |

Reducing shaping delayed the decline. Doubling it worsened the early result. Removing it from initialization produced a weak baseline with almost no joint success. It would be misleading to call this a fix.

## The decisive matched-input check

Reuse every raw one of the control's 688 × 16 episode draws for each of seeds 10–12. The same action histories, scenario IDs, masks and learner inputs are consumed in the same order. Only target construction changes. Live feedback cannot explain differences between these rows.

| Coefficient on next value | Coefficient on Φ(next) | Teams at 720 /300 | Teams at 1,200 /300 |
|---:|---:|---:|---:|
| 0.99 | 0.99 | 0 | 0 |
| 0.495 | 0.99 | 178 | 126 |
| 0 | 0.99 | 44 | 119 |
| 0.495 | 0.495 | 0 | 1 |
| 0 | 0 | 0 | 0 |

Reducing only the weight placed on future value rescues many completions on identical replay. Matching the two discounts removes that advantage. With coefficients β on the continuation and κ on the potential, the extra term relative to matched potential shaping is (κ − β) Φ(next). In this task that term favors short remaining paths. **The rescue changes the objective.** It is evidence about the tension between dense progress feedback and learned continuation, not an improved estimate of the original long-horizon return.

## Six-seed stress check

The initial three training seeds were 10–12. We then generated three consecutive additional baselines, 13–15, and observed their collapse before the intervention comparison. Each fit reused the same 100 validation starts. Fresh scores use 100 separate starts on the training layout. No secondary test data were opened. These are exploratory paired measurements with six training replicates, not 600 independent fits.

| Live continuation | Validation teams at 720 /600 | At 1,200 /600 | Fresh training-layout teams at 1,200 /600 |
|---|---:|---:|---:|
| Original one-step QMIX | 1 | 0 | 0 |
| Learning rate divided by ten | 205 | 41 | 42 |
| [Five-step target](multistep.md) | 0 | 0 | 0 |
| Immediate shaped reward regression | 270 | 455 | 524 |

All four start from 184/600 validation teams. Immediate regression finished 73, 77, 72, 69, 85 and 79 teams per 100 on the six fits. It removes continuation while keeping the original directional progress reward. A policy that is good at short paths can still fail in a corridor that requires a long detour or a temporary sacrifice. Keep this as a separate, short-sighted navigation baseline.

## Interpretation

The 512-update actor and adjacent-goal rule served as separate references. A lower training loss did not establish better joint completion. The [retirement-aware comparison](retirement.md) measured the effect of estimating the remaining team value under the original objective.

The [original factorial protocol](ablation-plan.md), [additional controls](stability-plan.md) and [centering plan](centering-plan.md) distinguish the initial study from follow-up experiments. The action-pair analysis, execution override, matched-discount comparisons and five-step check were added after seeing earlier results. The earlier [exploration-floor experiment](collapse.md) remains separate.
