# Can a robot make room before the first block?

**Practice on related corridors mattered most.** Giving the silent GRU 256 bay episodes in its next 512 updates raised team completions from 8/48 to 39/48 against the same amount of extra shelf training. It entered the bay early and finished in 25/48 cases. The best communicating model finished 40/48 but entered early and finished in 20/48. None of the unmodified learned policies passed cleanly on the original pocket at these endpoints.

[Replay the paired decisions offline](../results/bays.html) · [Run the study](bay-runbook.md) · [Per-seed results](../results/bay.csv) · [Paired gains and losses](../results/bay-paired.csv)

![Passing-bay success at the main and matched continuation endpoints](../results/bay.svg)

## What counts as a yield?

Two opposing robots, A and B, must swap ends of an aisle. A starts beside the only side bay. C and D have one-step jobs. With four agents, 24 ticks and POGEMA's simultaneous blocking rules, a feasible schedule has A step aside, wait twice and exit once B clears the entrance. [The original challenge](conflicts.md) includes a reachability check.

The main endpoint requires a member of the pair to **enter the bay strictly before the first blocked command of either A or B, and all four robots to finish**. A same-tick tie fails. A wall hit and a move rejected because of another robot both count as blocks. Explicit waits do not. Entry may occur without successful passage. We also measured actual reversal of the pair's aisle order while one robot shelters, and clean completion with zero pair blocks across the whole episode. These events describe behavior. They cannot identify the actor's intent.

## Why the original 16.7%?

1. **Few relevant decisions.** There is no one-cell side refuge on the training shelf map. Neither robot's initial pocket wall pattern occurs there. Across 54,474 active decisions in the final 1,536 baseline replay episodes, a looser opposing-junction pattern appeared 98 times. Only six decisions were strictly before the first block of either participant. One of those six took the open side. This [exposure check](bay-exposure.md) covers the final replay windows. It cannot count everything that was evicted.
2. **The first decision loses most cases.** A initially went forward in 32/48 cases and entered the bay in 10/48. In 32 episodes A never entered at all. Keeping the original network in control of every other decision while forcing A's first entry recovered 20 additional teams. The four remaining failures after a three-tick joint opening were all stranded exits. The [opening interventions](bay-prefix.md) retained real simulator state, recurrent history and previous commands.
3. **The reward cannot distinguish some ways of staying put.** In the eight original autonomous wins, A issued 16 wall-directed commands while B passed and zero explicit waits. Those blocked actions kept the bay occupied. A robot can maximize discounted arrivals without learning clean commands. We measured the distinction directly below.

| Frozen baseline with progressively more assistance | Teams finished /48 |
|---|---:|
| Greedy actor only | 8 |
| Force A into the bay on tick 1 | 28 |
| Also make A wait on ticks 2 and 3 | 38 |
| Follow the joint solution through tick 3 | 44 |

These assisted openings are diagnostic. They were excluded from all training runs and autonomous scores.

## Attention and communication under the same objective

At update 2,400, each row uses six fits and the same eight orientations of one pocket. The 240 transfer evaluations repeat [five additional assignments](bay-cases.md), each in eight orientations. Validation uses the same 100 ordinary starts per seed. All counts require four arrivals.

| Policy trained on shelves | Pocket /48 | Early + finish /48 | Additional bays /240 | Validation /600 |
|---|---:|---:|---:|---:|
| Silent GRU | 8 | **6** | 17 | 529 |
| Spatial attention | 11 | 3 | 19 | 529 |
| Heading radio | 10 | 3 | 23 | 513 |
| Attention and radio | 11 | 5 | 19 | 526 |
| Equal-weight pooling | 7 | 3 | 15 | 515 |
| Pooling and radio | 10 | 3 | 21 | 517 |

Spatial attention gained eight pocket wins and lost five on the same cases versus the silent GRU. On the early endpoint it gained three and lost six. It tied the equally sized pooling control on early success. The attention branch did not reliably improve preemptive yielding here. The differences are small and the orientations reuse the same geometry. Six training seeds do not establish equivalence or a general algorithm ranking.

The [policy implementation](../scripts/bay_policy.py) retains the original local GRU and adds separate goal-conditioned attention over wall and peer location sets. A zero-initialized projection preserves the original output at initialization. The pooling control uses the same 9,957 parameters and a learned set-versus-null gate, but weights all visible members equally. The raw actor has 9,269 parameters. Attention has no teammate IDs, path table, global coordinates or future actions.

The earlier broadcast reports past blocks. Here, before each action, each active sender encodes the cardinal direction most aligned with its clipped goal in two bits. Ties follow action order. With two or more live robots, a receiver gets a single Boolean that indicates a visible robot one or two cells straight ahead reporting the opposite direction. The simulator uses position to associate visible senders. No actor sees another goal, full state or priority assignment. This is a synchronous, hand-designed alert protocol. A learned dialogue or a reservation protocol might behave differently.

## Change only the practice mix

Fork each of the four primary models at update 2,400, retaining online and target weights, optimizer, sampler and replay. Continue for 512 updates. In the mixed branch, two of the four worlds collect shelf episodes and two collect live corridor episodes. Each model sees all 24 training assignments. Neither branch uses a teacher.

| Policy | Pocket, more shelves → mixed /48 | Early + finish /48 | Transfer teams /240 | Transfer early + finish /240 | Mixed validation /600 |
|---|---:|---:|---:|---:|---:|
| Silent GRU | 8 → 39 | **4 → 25** | 18 → 121 | 1 → 8 | 538 |
| Attention | 13 → 36 | 4 → 21 | 32 → 111 | 0 → 8 | 542 |
| Radio | 7 → 40 | 3 → 20 | **23 → 137** | 0 → 2 | 538 |
| Attention and radio | 11 → 32 | 6 → 18 | 34 → 114 | 1 → 2 | 557 |

All six seeds improved pocket completions with practice in every primary arm. The silent GRU gained 32 cases and lost one. On the transfer set the practiced radio beat the practiced silent model on 51 cases and lost 35. Yet early success was rare there for all arms. The five layouts include backing up to reach a bay and waiting for another helper to clear. For the practiced silent model the five team counts in order of increasing starting gap were 25, 28, 5, 34 and 29 out of 48. These are distinct assignments, so gap alone cannot explain differences.

The [practice layouts](../scripts/bay_practice.py) use eight board masks with three assignments each. The boards are disjoint from evaluation. Local patterns intentionally overlap. In eight assignments A receives its original initial observation and in eight others B does. None reproduces both simultaneously. The training layouts have an extra spur beyond an endpoint that also permits a longer passing maneuver. Both routes have verified schedules. The contrast estimates the effect of this whole distribution change. It does not isolate which feature of the practice boards mattered.

## Is communication necessary?

A [silent sensor rule](bay-rule.md) built with knowledge of the original geometry solved 8/8 original cases without a block. It solved only 8/40 additional cases. The original maneuver is observable locally. This leaves open whether other conflicts need messages.

The radio-trained actor did use its link. Muting the practiced radio-only model reduced pocket completions from 40 to 20 and transfer completions from 137 to 43. On the transfer set, restoring the link gained 96 cases and lost two. The silent GRU trained throughout without that input still completed 121/240. Muting measures reliance of one trained model. Comparing separately trained actors measures the value of providing the channel during training and execution.

| Practiced radio-only actor | Pocket finishes /48 | Early + finish /48 | Transfer teams /240 |
|---|---:|---:|---:|
| Alert each tick | 40 | 20 | 137 |
| Only the first alert | 30 | 20 | 53 |
| Suppress only the first alert | 38 | 10 | 134 |
| Previous tick's decoded alert | 35 | 9 | 126 |
| Muted throughout | 20 | 10 | 43 |

The [timing diagnostic](../results/bay-delay.csv) changes delivery after decoding and leaves weights fixed. A stale alert can help or hurt. For example, the practiced attention-plus-radio actor improved from 32 to 38 eventual pocket completions with one-tick delay, but its early score fell from 18 to 15. No training used delayed alerts. The on-time practiced radio-only policy sent 1,896 logical bits across 48 original pocket episodes. This excludes headers, association, scheduling and software overhead. A simulated tick has no measured conversion to milliseconds. Nothing here establishes compliance with the 40 ms delivery budget.

## Why zero clean passes?

None of the primary learned policies reversed the pair's order before the first block on the original pocket, even after practice. In a [separate diagnostic](../results/bay-wait.csv), all 384 recorded command sequences for the four primary policies at the shelf and practice endpoints were replayed after replacing moves into static walls with waits. Every position, arrival time and completion outcome stayed identical. With an unchanged position and retirement path, the distance potential and discounted arrival return also stay identical. The replay fixes all later commands.

In live execution the same local filter changes the previous-action embedding. Subsequent commands can change. For the practiced silent GRU, the following differences are consequential.

| Execution | Teams /48 | Zero pair blocks and team finish /48 |
|---|---:|---:|
| Raw policy | 39 | 0 |
| Recorded commands, wall attempts relabeled and replayed | 39 | 24 |
| Execute waits at walls and let the GRU respond | 32 | 22 |

The filter lost seven eventual completions on net. Its clean scores belong to the hybrid execution rule. A wait is also distinct from a move blocked by another robot. In the [interactive replay](../results/bays.html), compare the default seed 16 at tick 2. The mixed-practice actor holds the bay with a wall attempt while B advances. The shelf-only actors contest the entrance.

## Interpretation

The practiced silent GRU served as the low-complexity baseline. Neither communication nor attention was necessary for the observed completions. The [wall-action study](walls.md) measured the effects of masking and wait conversion on clean passage under the same reward.

The original [retirement-aware QMIX objective](retirement.md) and the secondary test split remain intact. These are CPU simulation results. They resolve the original pocket's information question more narrowly than its general coordination problem.
