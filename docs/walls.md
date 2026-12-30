# Clean yielding under a fixed QMIX objective

**A static action mask produced clean passing on six of eight unseen layouts.** Training and executing with the mask gave 61 clean yields in 384 cases. Changing how the agent explored increased that count to 76. Both methods still failed to yield cleanly on two layouts, and neither learned a clean episode that was independent of the mask.

[Replay the decisions](../results/walls.html) · [Run on CPU](wall-runbook.md) · [Protocol](wall-plan.md) · [Per-seed results](../results/wall.csv) · [Paired changes](../results/wall-paired.csv)

## What counts as clean?

Within 24 ticks, all four robots must reach their goals. A and B must exchange order while one shelters in the bay. Neither can issue a command that gets blocked at any point, including after passing. A stay command is allowed. We separately checked helper robots C and D. In every clean yield reported on the new layouts, the helpers were also block-free.

The [eight new assignments](wall-cases.md) are distinct even under translation, rotation and reflection. Each was run in eight orientations for each of six fitted policies per treatment. That gives 384 repeated cases, with **six training replicates**. The test set includes a bay behind a robot, approaches from outside sensor range and bends beyond the entrance. A feasibility tape solved every case cleanly. No tape entered training. The original pocket and the five previously inspected transfer assignments are reported separately. The project's secondary test split remains closed.

## Train and execute with the same rule

| Training and execution | Original clean /48 | Fresh teams /384 | Fresh clean /384 | Ordinary validation /600 |
|---|---:|---:|---:|---:|
| Raw five actions | 0 | 141 | 0 | 538 |
| Convert wall moves to waits | 0 | 2 | 0 | 2 |
| Mask wall moves | 28 | 208 | 61 | 560 |
| Mask greedy choices, convert exploratory wall moves | **30** | **212** | **76** | **563** |

The last row is labeled **Bridge** in the charts and code. During exploration the usual mask samples uniformly over the legal actions, including stay. Bridge samples uniformly over all five actions and converts invalid draws to stay. With three neighboring walls and one exit, the two exploration rules stay with probabilities 1/2 and 4/5. Both use the same greedy and bootstrap selector. This contrast isolates the exploration rule within a masked policy. It does not establish a generally better exploration schedule.

![Paired static action results with the execution-only controls](../results/wall.svg)

At the [shelf checkpoint](../results/wall-shelves.csv), before the 512 mixed updates, the mask already achieved 38 clean yields on the new layouts and Bridge achieved 22. The final clean counts across the six seeds were 5, 7, 25, 16, 1, 7 for masking and 19, 3, 14, 11, 16, 13 for Bridge. Switching to Bridge gained 49 cases and lost 34. Each won on three seeds. The 15-case net difference is a promising observation with substantial training variability.

The [older transfer set](bay-cases.md) remains difficult. Masking finished 115/240 teams with 10 clean yields and Bridge finished 116/240 with 13 clean yields. Raw finished 121/240 with zero clean yields. The gain in eventual completion on the eight new layouts does not extend to every set.

## What training contributed

With the original actor weights frozen, adding a mask at evaluation alone produced **13/384 clean yields and 47/384 finishes**. Training with that same mask produced 61 and 208 respectively. It gained 54 clean cases and lost six relative to the execution-only mask. Every seed improved. The training history matters even under an identical execution rule.

Converting wall moves to waits on the original frozen weights produced **53/384 clean yields and 116/384 finishes**. Comparing the fully trained mask with this inexpensive filter, clean yields rose by eight on net with 41 gains and 33 losses. Two seeds improved, three declined and one tied. Eventual finishes rose by 92 and improved in every seed. The case for masking is stronger on completing the task than on maximizing clean yields alone.

## Why conversion collapsed

For conversion, the actor first ranks all five commands. If the winner points into a wall, the robot executes stay. The primary implementation stores that stay, remembers it and trains its utility. The next online choice also maps to stay before gathering the delayed utility. The rejected wall proposal can remain highly ranked because it never receives direct action credit on that observation. Shared parameters and centering still give indirect gradients.

In ordinary validation **36,876 of 47,194 active decisions** in this arm were wall proposals converted to waits. That is 78.1%. Only 2/600 teams finished. Poor navigation was already visible at the shelf endpoint, with 1/600 teams finished.

An [exploratory comparison](wall-credit-plan.md) followed the first observed failure. We kept conversion at every simulator step and fed the GRU the executed command. We preserved the requested action as a separate label and applied the same Double-Q update to the proposal interface, including the next proposal. This changes which action receives credit and which action the target evaluates. Reward and loss stay fixed.

| Wall-to-wait treatment | Validation teams /600 | Fresh teams /384 | Fresh clean /384 |
|---|---:|---:|---:|
| Credit the executed command | 2 | 2 | 0 |
| Credit the proposal | 525 | 159 | 55 |
| Convert only at execution after raw training | 515 | 116 | 53 |

With proposal credit the converted share fell to 1,274 of 21,698 validation decisions, or 5.9%. All six fits improved over executed-command credit. The contrast supports a credit-assignment explanation for the failure of this implementation. It does not isolate the current utility update from the changed next-action index or the subsequent changes in visited states.

## Did the robot learn to wait?

The [offline replay](../results/walls.html) starts at tick 3 of a mirrored bend with seed 18. Both teams finish. The raw robot keeps its place by trying to move into the wall. The masked model ranks wait first even before masking at this tick. Earlier the mask intervened, so this episode still depended on it.

- In **3/61** clean mask episodes and **5/76** clean Bridge episodes the sheltered robot's unmasked top choice was wait at the moment its teammate passed. In the remaining cases the mask selected wait as the best legal command. No clean episode in either arm avoided a wall proposal by both passing robots throughout.
- Removing the mask from the trained masked model cut team finishes from 208 to 18 on fresh cases. Bridge fell from 212 to 22. Both produced zero clean yields after removal. The unmasked scores of invalid actions have limited meaning in a masked learner. The operational lesson is to ship the selector together with the weights.

## Where the mask stops helping

[Layout counts and opening diagnostics](../results/wall-layouts.csv) show the following results. Each cell counts cases out of 48. The last column is the exploratory credit comparison.

| New layout | Mask teams | Mask clean | Bridge teams | Bridge clean | Proposal credit clean |
|---|---:|---:|---:|---:|---:|
| short_mouth | 42 | 20 | 45 | 21 | 28 |
| short_back | 24 | 0 | 27 | 0 | 4 |
| turn_mouth | 29 | 13 | 30 | 20 | 4 |
| turn_meet | 20 | 0 | 26 | 0 | 3 |
| far_mouth | 22 | 4 | 15 | 4 | 3 |
| far_meet | 28 | 13 | 25 | 13 | 8 |
| far_back | 11 | 1 | 9 | 4 | 3 |
| far_bend | 32 | 10 | 35 | 14 | 2 |

The proposal-credit variant achieved at least one clean pass on all eight assignments. Its 55 successes also include 28 on a single layout. That is evidence of feasibility with considerable concentration.

Two post hoc opening checks help explain the remaining failures. On **turn_meet**, both robots requested the empty entrance simultaneously on tick one in 43/48 masked cases and 45/48 Bridge cases. Each action was individually legal. On **short_back**, a helper must vacate the cell beside the bay and one robot must back up. Both initially waited in 32/48 masked cases, yet 37/48 had a pair block within two ticks. Bridge blocked within two ticks in 42/48. A wall-only mask provides no precedence rule.

For Bridge, 133 fresh episodes never entered the bay. Of 251 that entered, 219 reached passage and 212 finished. Of those 212, 106 entered at or after a pair block, 30 entered early but later incurred a block and 76 stayed clean. Another study could isolate entry priority on the two difficult openings with frozen actors, an explicitly timed one-robot wait intervention and a new set of layouts for any subsequent training comparison.

## What stayed fixed

All 24 planned fits and six exploratory fits ran locally on CPU with seeds 16–21. Each started from initialization, ran 2,400 shelf updates and then 512 updates with 256 live practice episodes. The same four collection worlds, episode keys, sampled indices, 16 full episodes per update and 256-episode FIFO were used throughout. Different behavior changes data and collection ticks, so the common tick-based exploration schedule can reach different epsilon values at a given early update.

The [selector](../scripts/wall_policy.py) uses the four adjacent static obstacle cells of the 5×5 local observation. Stay is always valid. Peer cells remain eligible. All arms use the silent shared GRU and [retirement-aware team value](retirement.md), the same potential-shaped team reward, discount 0.99, one-step Double-Q, Huber loss, Adam and target copy every 50 updates. The online next-action rule can change the numerical target under this fixed objective. Timeouts retain the final observation. No new reward, action penalty, teacher, communication protocol or attention layer was introduced. The raw control reproduced the preceding study's 17,472 updates on all common fields, checkpoint digests and earlier evaluations.

## Reference policy and scope

The [frozen reference](masked-baseline.md) records all six standard masked policies. The [HFO study](hfo.md) measured player identity and action timing independently of this POGEMA comparison.

These are simulation outcomes. Reliable transfer, a production safety claim and a 40 ms deployment guarantee remain unestablished.
