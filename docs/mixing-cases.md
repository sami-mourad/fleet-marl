# Eight unseen passing layouts for the mixer comparison

![A bay maneuver and an oscillating route from the same start](visuals/replay/paired.gif)

The [fixed test set](../scripts/mixing_cases.py) contains eight different single-refuge aisles. Each has four rotations and their reflections, giving 64 assignments per trained policy. Treat the orientations as repeated tests of one geometry. The boards and their scripted solutions were locked before scoring a learned actor.

A and B need to trade ends in a one-cell-wide aisle. Four layouts start the pair within each other's 5×5 field of view. Four start them farther apart. Five have a second turn beyond the meeting area. In the backtracking layout C occupies the bay entrance at reset. Every layout requires a hold inside the refuge.

| Layout | Initial straight cells | Cells down | Further cells right | Starting gap | Entrance index | Scripted yielder | Script ticks |
|---|---:|---:|---:|---:|---:|---|---:|
| near_left | 7 | 1 | 0 | 1 | 3 | A | 9 |
| near_right | 6 | 2 | 1 | 1 | 4 | B | 9 |
| step_meet | 7 | 1 | 1 | 2 | 4 | A | 10 |
| step_back | 8 | 1 | 1 | 2 | 2 | A | 15 |
| step_right | 7 | 3 | 2 | 3 | 5 | B | 12 |
| step_left | 8 | 2 | 1 | 3 | 3 | A | 14 |
| deep_right | 8 | 4 | 0 | 4 | 4 | B | 13 |
| deep_left | 9 | 4 | 0 | 5 | 6 | A | 15 |

## Read the assignments

Before rotating, number the path from zero at row 4, column 0. The path runs right, then down and, for five layouts, right again. The refuge is one cell above the entrance. A starts at index 3 and B starts the indicated gap ahead. A aims for the far endpoint, B for index 0. C moves from index 2 to 1. D moves from the third-last cell to the second-last cell. The two helpers retire on arrival.

The scripts show one clean solution. C and D clear first. One robot moves to the entrance, parks in the bay, waits for the other to pass and leaves. The simulator checks every joint command. All 64 tapes finish within 15 of the available 24 ticks, with no blocked commands or mask interventions. The yielder and timing in the table belong only to those feasibility checks. Either robot can yield in policy evaluation.

## Verify novelty and reachability

The [tests](../tests/test_mixing_cases.py) compare the shapes after allowing arbitrary translation, rotation and reflection. Each differs from the other seven and from the old crossing, pocket, bay transfer, wall-action and practice boards and the training and validation shelves. Neither player's full initial local observation matches any robot's reset observation on the 24 practice assignments. Individual features and later observations may recur. No claim of statistical independence follows from these exclusions.

A separate reachability search removes helpers and the time limit. It explores the pair's possible moves through the first reversal of order along the initial aisle. Sealing the bay makes reversal impossible. With it open, every first reversal requires one robot to hold inside while the other leaves the entrance. The path's bends preserve monotone progress along the initial axis. A tie in projected position never counts as a reversal. Both the direct simulator and batched masked evaluator replay the scripted solutions in the regression suite.

From the [CPU environment](reproduce.md), run the following commands in the source root.

```bash
python -m pytest -q tests/test_mixing_cases.py
python scripts/mixing_cases.py
```

The ordered boards, assignments and tapes have this SHA-256 digest.

```text
1d62075e3d6c0110ac4df0a3bae3ca28f2ab37970a186261c1e41d6f0746e40d
```
