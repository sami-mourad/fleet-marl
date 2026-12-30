# Why the pocket stays blocked

![A bay maneuver and an oscillating route from the same start](visuals/replay/paired.gif)

**The first move accounts for half the baseline failures.** Making A enter the side pocket on tick 1 rescued 20 of 40 failed teams and preserved all eight baseline wins. Further interventions show separate problems with timing, B getting past A, and A returning to the corridor.

This exploratory replay uses six frozen anchor actors trained from initialization for 2,400 updates, seeds 16–21. Each sees the same eight orientations of the original pocket fixture. The 48 cases reuse one geometry and six policies. The counts describe these particular cases. There was no additional training or test-split evaluation.

## Hold the actor fixed and vary the opening

A starts at the mouth of a side pocket. B approaches from two cells away. Their destinations are opposite ends of a single corridor. In the unrotated layout the joint witness moves A up into the pocket, holds A there for two ticks and moves B left three times. On tick 4 A can return safely. The fixture rotates or reflects these moves along with the map.

| Opening | B passes A | A exits early | No pass while A stays | A stranded after pass | Teams finished |
|---|---:|---:|---:|---:|---:|
| Baseline, fully greedy | 9 | 4 | 3 | 1 | 8 / 48 |
| Enter, force only A on tick 1 | 33 | 10 | 5 | 5 | 28 / 48 |
| Hold, force only A to enter and wait twice | 42 | 4 | 2 | 4 | 38 / 48 |
| Clear, force the joint witness through tick 3 | 48 | 0 | 0 | 4 | 44 / 48 |

In 32 baseline cases A never entered. Among cases with entry, each failure here was an actual exit before B passed, staying in the pocket without a pass, or remaining there after a pass. We count a pass only when B moves from the junction to the next cell toward its goal while A shelters in the pocket. B can reach that cell without passing A if A backs away down the corridor. C and D finished in every run, so A–B pair success equals team success.

### Choice, collision and response

- **Entering.** A initially aimed toward its goal 32 times, entered the pocket 10 times, aimed at a wall four times and backed up twice. Entry ranked first through fifth in 10, 23, 11, 4 and 0 cases. Its median utility minus the best other action was −0.0685. These are local actor scores over all five commands before any override. Their scale depends on the fitted network.
- **Passing.** Forcing A alone left all 48 first commands of B unchanged. B moved on tick 1 in 40 cases instead of 14 because fewer conflicts blocked the move. On tick 2 B changed its command in eight cases, all toward its goal, while its position differed in 34. Most of the positional change can occur without a new choice by B.
- **Staying clear.** In all eight autonomous wins, A stayed out of the way by issuing 16 moves into walls while B passed. A issued zero explicit waits in that interval. In the 28 wins after forcing entry alone, 53 of the 56 corresponding commands hit walls, one attempted a blocked exit and two chose wait. Stationary positions alone give a misleading impression of deliberate waiting.
- **Leaving.** After the full three-tick prefix, A ranked the free exit first at tick 4 in only 16 cases, second in 19, third in 10 and fourth in three. The median exit margin was −0.0569. A exited at tick 4 in 16 cases and later in 28, as late as tick 13. In the remaining four, B reached its goal while A aimed into a wall on all 21 remaining ticks. That accounts for all 84 stranded commands.

| Training seed | Baseline | Enter | Hold | Clear |
|---|---:|---:|---:|---:|
| 16 | 3 | 6 | 7 | 8 |
| 17 | 1 | 4 | 7 | 7 |
| 18 | 3 | 6 | 7 | 8 |
| 19 | 0 | 2 | 4 | 7 |
| 20 | 1 | 6 | 6 | 6 |
| 21 | 0 | 4 | 7 | 8 |

Each column counts teams out of eight. Comparing successive columns on the same cases recovered 20, 10 and six teams with zero losses. The interventions supply privileged decisions. They change observations, collisions, previous commands and recurrent history together. The extra completions measure what an assisted opening can unlock. They do not establish why the network learned the ranking, whether it planned a yield, or whether it would coordinate on a new map.

## Reproduce and inspect

Historical replay requires separate evidence outside this release. From the project root, use the archived training evidence directory that contains `scratch/anchor-16` through `scratch/anchor-21`. Replace `EVIDENCE_ROOT` with that directory. The selected output directory must be new.

```sh
python scripts/bay_prefix.py EVIDENCE_ROOT runs/bay-prefix
python -m fleetbench verify runs/bay-prefix
python -m pytest -q tests/test_bay_prefix.py
```

[The replay script](../scripts/bay_prefix.py) verifies training receipts and actor hashes. It checks all 48 baselines against the original conflict records and replays all 192 action tapes in POGEMA. The actor runs every tick, including the forced prefix. Its next input includes the command actually issued, even when blocked, and the recurrent state carries through handoff. The real observations, retirement masks, collision rules and 24-tick horizon are unchanged.

`summary.json` holds pooled and per-seed counts, timing histograms and matched changes. `cases.jsonl` has one line per seed and orientation, including each arm's raw local utility vectors for A and B, greedy proposals before overrides and retirement masks, simulator commands, positions and arrival ticks. Action order is stay, up, down, left, right. Tick zero is reset. A missing event is null in a trace and `none` in a histogram. `run.json` and `manifest.json` record provenance and hashes.
