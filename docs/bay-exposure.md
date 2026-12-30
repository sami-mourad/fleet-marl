# Did training show the actor a passing bay?

![Passing-bay success and ordinary navigation by policy](../results/bay.svg)

**The shelf map cannot produce either robot's initial 5×5 pocket wall pattern.** It does contain junctions where a robot can step aside. In the last 256 full episodes from each of six [retirement-aware runs](retirement.md), only 19 junction decisions showed two opposing goal markers before either robot had experienced a block. One took the open side. This is a post hoc check on the original silent runs. It leaves open how well a policy could generalize from other encounters.

[Counts by seed and action](../results/bay-exposure.json) · [Diagnostic code](../scripts/bay_exposure.py) · [Conflict cases](conflicts.md) · [Passing-bay study plan](bay-plan.md)

## Which views can occur?

At each free cell, consider each cardinal direction as forward. Count a pose once even if both side exits are open. The first five conditions below are cumulative. They use the map alone.

| Condition | Training shelf | Canonical pocket |
|---|---:|---:|
| All poses | 252 | 40 |
| Aligned, two free cells ahead | 126 | 14 |
| Side, at least one adjacent lateral exit | 88 | 2 |
| Through, also two free cells behind | 56 | 2 |
| Junction, exactly one lateral exit | 44 | 2 |
| Refuge, that exit leads to a one-cell dead end | 0 | 2 |
| Wall pattern of A at reset | 0 | 2 |
| Wall pattern of B at reset | 0 | 1 |

The last two rows are separate comparisons against simulator resets in all eight rotations and reflections, matching forward to the goal direction. A starts beside the bay, B two cells away. The pocket count uses a single canonical board. Each wall mask includes the simulator's solid border and the empty ring beyond it. The diagnostic checks this construction against every active shelf observation. The wall mismatch alone rules out an exact sensor match, regardless of agent placements or exploration.

## What was in replay?

The six original scratch `anchor` checkpoints at update 2,400 contain episodes 2,159–2,414 each. These give 1,536 complete episodes, 54,474 active agent decisions and 6,144 of those at reset. Exclude padding and retired agents. A decision belongs to one focal robot at one tick. Repeated ticks and both perspectives of a pair may count.

For **aligned**, the robot must see a peer and its own clipped goal marker both two cells straight ahead with an empty cell between. From **side** onward at least one lateral exit must also be unoccupied. **Opposed** starts from side and requires the peer's own marker to point two cells back. This extra information is available to the analyst only. Clipped markers can stand for goals on or beyond the marked cell. The two robots need not actually swap places. **Exact** matches all three local sensor planes in any fixture orientation, with a silent message. This comparison omits recurrent history.

| Cue | Decisions | At reset | Episodes | Neither blocked earlier | Strictly before either block | Open-side steps in strict subset | Replay copies |
|---|---:|---:|---:|---:|---:|---:|---:|
| Aligned | 1,139 | 29 | 413 | 308 | 212 | 44 | 9,652 |
| Side | 729 | 20 | 340 | 217 | 160 | 44 | 6,205 |
| Through | 419 | 4 | 203 | 113 | 80 | 11 | 3,507 |
| Junction | 255 | 4 | 125 | 69 | 49 | 4 | 2,168 |
| Refuge | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Opposed | 199 | 0 | 42 | 38 | 14 | 4 | 1,750 |
| Opposed and junction | 98 | 0 | 22 | 19 | 6 | 1 | 789 |
| Exact A or B | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

A block means a nonzero action left the robot in place. At decision time, neither-blocked-earlier includes the command that causes a first block. The strict count also excludes that tick, so it conditions on the result of the action. Among the 19 opposed junction commands issued with no earlier pair block, 13 went forward, two backward, two toward the closed side, one sideways into the opening and one waited. In the strict subset, two went forward, two backward, one sideways and one waited.

| Seed | Active decisions | Opposed junctions | Neither blocked earlier | Strictly before either block | Strict open-side steps |
|---|---:|---:|---:|---:|---:|
| 16 | 9,336 | 15 | 1 | 0 | 0 |
| 17 | 8,860 | 16 | 5 | 0 | 0 |
| 18 | 8,980 | 11 | 4 | 3 | 1 |
| 19 | 9,024 | 11 | 3 | 0 | 0 |
| 20 | 8,938 | 5 | 3 | 2 | 0 |
| 21 | 9,336 | 40 | 3 | 1 | 0 |

Counting the focal robot's blocks alone gives 22 opposed junction decisions with no prior block, nine strictly before the first block and two open-side steps among those nine. The JSON gives both definitions for every cue. Replay copies count logged optimizer draws of each complete episode multiplied by its matching decisions. Of the 1,536 retained episodes, 1,452 were sampled at least once. Repeated draws can expose a learner to the same decision many times. The final rings tell us nothing about the frequency of the relaxed cues in evicted episodes.

## What happened on the pocket?

Across the archived 48 greedy resets at update 2,400, A entered the bay immediately 10 times and the team finished six of those cases. A issued forward 32 times with two team finishes. The other four wall attempts and two backward commands yielded no team finishes. These counts use team completion alone. The [new plan](bay-plan.md) also measures when entry occurred relative to the pair's first block.

This association cannot establish what would have happened had A chosen a different action. The 48 cases reuse eight orientations and six fitted policies on the same base geometry. Training used 5% exploration in the retained episodes. A sideways move could reflect exploration or ordinary routing. Nothing here establishes that a radio is necessary or that a particular change would improve coordination.

## Reproduce without training

Historical replay requires separate evidence outside this release. Use the [CPU setup and trusted retirement evidence](retirement-runbook.md) from the original archive. Run from the repository root with a fresh output directory. The input directory must contain `scratch/anchor-16` through `scratch/anchor-21`, including the complete checkpoints and update receipts.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python scripts/bay_exposure.py ../retirement-evidence runs/bay-exposure
python -m fleetbench verify runs/bay-exposure
cmp results/bay-exposure.json runs/bay-exposure/bay-exposure.json
python -m pytest -q tests/test_bay_exposure.py
```

The script verifies source manifests, run settings, checkpoint state digests, replay cursors and legal draw ranges. It writes `poses.jsonl` for every static pose, `contacts.jsonl` for each aligned agent decision, `fixture.jsonl` for archived resets, the count summary and a provenance record. It performs no learning or new policy evaluation.
