# M3 · Does learned mixing help robots yield?

[Compare two policies in the same aisle](../results/mixing.html) · [Review the paired test plan](mixing-plan.md) · [Inspect the new layouts](mixing-cases.md) · [Reproduce on CPU](mixing-runbook.md)

**QMIX led the matched VDN sum by 16.67 percentage points in clean yielding.** The strongest clue to the reason came from a separate experiment. Keeping every agent's utility weight equal and adding a learned state value recovered 55 of the 64 additional successes in aggregate. The remaining advantage for QMIX was small and sensitive to a single training seed.

![Clean yields by paired training seed and ordinary validation completions](../results/mixing.svg)

A clean yield requires all four robots to reach their goals within 24 ticks. A and B must reverse order while one shelters in the bay. Neither can make a blocked move at any point. Masking a wall proposal before dispatch is allowed. All clean yields in the new set also passed the stricter test of zero blocked commands from any of the four robots.

## The controlled comparison

The [baseline](masked-baseline.md) is an anchored, masked QMIX variant. The primary experiment replaces its learned mixing network with an additive VDN residual. Both retain the same fixed sum of per-agent route estimates, retirement handling, action centering and scale. This comparison applies to this training recipe. It does not estimate the best performance of independently tuned algorithms.

| Final outcome | QMIX | VDN | Sum + state value¹ |
|---|---:|---:|---:|
| Clean yields on eight **new** layouts | **65/384** | 1/384 | 56/384 |
| Four arrivals on new layouts | 220/384 | 4/384 | 215/384 |
| Passed in shelter before the first pair block | 66/384 | 2/384 | 57/384 |
| Clean yields on the previous eight layouts | 61/384 | 4/384 | 41/384 |
| Clean yields on the original bay | 28/48 | 2/48 | 22/48 |
| Ordinary validation teams finished | 560/600 | 11/600 | **569/600** |

¹ The third column is an [exploratory follow-up](mixing-offset-plan.md) specified after seeing the primary result. It reuses the same evaluation cases.

For the primary test, eight [new geometries](mixing-cases.md) were locked before scoring. Each has eight rotations or reflections. All 64 assignments have a scripted clean solution in 9–15 ticks. None of the board shapes appeared in practice or earlier evaluation, even after translations, rotations and reflections. These are designed challenges within the same narrow-aisle task family. The previous eight layouts were kept separate.

All six paired seeds favored QMIX. Across the new cases, 65 were clean for QMIX alone, one for VDN alone, none for both, and 318 for neither. QMIX led on seven geometries. On `step_meet`, both scored zero. Removing any one seed left a lead of 11.25–19.69 points. Removing any one geometry left 13.39–19.05 points.

The [paired sign-flip calculation](../results/mixing.json) uses the six seed differences of 10, 5, 28, 12, 1 and 8 clean yields out of 64. Under within-pair exchangeability, two of the 64 sign assignments give an absolute sum at least as large as observed, for a two-sided p-value of 0.03125. The 384 cases share layouts, orientations and trained weights. Six seeds give a coarse reference distribution and the layouts were not randomly sampled.

## What explains the gap?

**The additive learner also struggled with basic navigation.** At update 2,400, before mixed practice, QMIX completed 547 of 600 ordinary teams and VDN completed nine. Clean yields on the new layouts were 37 and zero. After 512 more updates with identical practice assignments, the counts were 65 and one. The primary contrast includes a large difference in how well the agents learned to move at all.

Let $u_i$ denote robot i's selected utility after subtracting the mean of its five action scores. Let $m_i$ indicate a live agent. Each learner uses the same additive route prior $P(s)$ and learns a residual $R$ in $Q_{team}=P(s)+0.02 R$, with a terminal team value of zero.

| Learner | Residual |
|---|---|
| QMIX | $F_\theta(s,m \odot u)$, a learned monotone function |
| VDN | $\sum_i m_i u_i$ |
| Sum + state value | $F_\theta(s,0)+\sum_i m_i u_i$ |

The follow-up trains a fresh network from the same per-seed initialization. It evaluates the QMIX module at zero utilities to produce an action-independent intercept. Each live utility then has derivative one in the residual. This removes learned differences in the marginal utility weights while retaining a way to correct the prior from the team state. The intercept is used only in training. There is no extra information at action selection.

The additive control reached **56/384** clean yields, leaving a QMIX advantage of **9/384 or 2.34 points**. The policies succeeded together on 24 cases. QMIX alone solved 41 and the control alone solved 32. The seed differences were −4, 0, +12, +4, −1 and −2. Removing seed 18 reversed the lead to −3/320. This study supports keeping a learned state correction. It gives limited evidence that learned utility weighting itself improves yielding. The remaining difference can also include scaling, nonlinearity and changes in collected experience.

## What the wall mask reveals

| Passing pair on the new layouts at update 2,912 | QMIX | VDN | Sum + state value |
|---|---:|---:|---:|
| Raw first choice pointed into a wall during play | 8,104/12,200 | 17,961/17,961 | 8,385/12,492 |
| Raw first choice pointed into a wall at reset | 436/768 | 768/768 | 420/768 |
| Best legal utility below the five-action mean at reset | 119/768 | 761/768 | 102/768 |
| Clean passes with an unmasked wait as the first choice at reversal | 3/65 | 0/1 | 4/56 |

These wall proposals were filtered before dispatch. The [reset probe](../results/mixing-reset.csv) compares A and B on identical initial observations before policies change the trajectories. For VDN, even the highest legal action had a negative centered utility on 761 of 768 opening decisions. Subtracting the five-action mean lets high scores on unavailable actions pull every legal utility downward. That offers a way to represent a negative correction to the fixed route estimate. The traces show this pattern but cannot establish that it caused the failure.

No clean pass in any arm was free of wall proposals throughout the episode. A deployed controller must preserve the mask. In the [replay](../results/mixing.html), compare the original first choice to the dispatched action and use the comparison selector to inspect the exploratory control.

## Budget and engineering review

Each fit starts from scratch with one shared 9,269-parameter GRU. The actor, legal exploration, greedy selector, replay and target masks, one-step Double-Q loss, potential shaping, Adam at 0.0005, discount 0.99 and target copy every 50 updates are fixed. There are no messages. Each seed receives 15 prefill episodes and 2,912 live episodes. The last 512 include 256 practice episodes. Every update draws 16 whole episodes from a 256-episode buffer.

| Local CPU measurement across six fits | QMIX | VDN | Sum + state value |
|---|---:|---:|---:|
| Optimizer updates | 17,472 | 17,472 | 17,472 |
| Collected team ticks | 267,756 | 415,400 | 265,902 |
| Median elapsed seconds per training run | 95.46 | 89.53 | 93.59 |
| Additional mixer parameters allocated | 22,881 | 0 | 22,881 |

The offset network still allocates weights multiplying zero inputs. Those weights cannot learn a utility-dependent coefficient. Six single-thread CPU processes ran concurrently. The offset runs used a separate wave. Timing includes collection, updates, logs and checkpoint writes. These are descriptive training costs. Deployment latency was outside this experiment.

All arms used the same scenario and practice assignments, initial actor tensors and replay draw indices. Their first four consumed batches matched within seed. The fixed update and episode budgets permit different numbers of active ticks as teams finish at different times. VDN used 55.1% more simulator ticks than QMIX. Epsilon followed the same tick-based schedule, so its value at a given update could differ. All 17,472 QMIX training records matched the frozen archive byte for byte. Checkpoint digests and all prior evaluation records matched too.

**Interpretation.** Masked QMIX remains the frozen reference. The additive state-value control narrowed the gap and the remaining lead depended on one training seed. These data cannot isolate a coordination benefit from unequal agent weights.

[Per-seed outcomes](../results/mixing.csv) · [Matched cases](../results/mixing-paired.csv) · [State-value comparison](../results/mixing-offset.csv) · [CPU costs](../results/mixing-cost.csv)
