# Eight new layouts for testing clean yields

![A bay maneuver and an oscillating route from the same start](visuals/replay/paired.gif)

These are [fixed evaluations](../scripts/wall_cases.py) for the wall action comparison. Each of the eight assignments appears in four rotations, with and without reflection. This gives **64 cases per trained policy**. Report variation across training seeds and layouts. The eight orientations of a layout share its geometry.

## What the robots must do

A and B need to exchange order in a one-cell-wide aisle to reach opposite endpoints. C and D each have a one-step delivery. All four robots start active. The only refuge is a one-cell bay with a single entrance. Six layouts have a bend at one end of the aisle. The first four layouts put A and B in each other's 5×5 view at reset. On the last four, they must approach before they see each other.

| Layout | Straight cells | Cells after turn | A–B gap | Bay entrance relative to A | Witness ticks |
|---|---:|---:|---:|---|---:|
| short_mouth | 8 | 0 | 1 | Beside A | 9 |
| short_back | 8 | 0 | 1 | One step behind | 12 |
| turn_mouth | 8 | 1 | 2 | Beside A | 11 |
| turn_meet | 9 | 1 | 2 | One step ahead | 11 |
| far_mouth | 8 | 2 | 3 | Beside A | 13 |
| far_meet | 9 | 2 | 4 | One step ahead | 14 |
| far_back | 8 | 3 | 4 | One step behind | 18 |
| far_bend | 9 | 3 | 5 | Two steps ahead | 15 |

The canonical route begins at B's goal on row 4, column 0, extends to the right, then turns down when specified. Number its cells from zero. A starts at index 3 and B starts the listed gap ahead. C starts on index 2 and aims at 1. D starts three cells from the far end, counting the endpoint, and moves one cell toward it. The bay sits one row above its entrance. In the two back layouts, C must clear the entrance. The goals and starts are all distinct.

## How to interpret success

The [existing scorer](../scripts/bay_eval.py) records passage at the first strict reversal of A and B along their initial axis. The terminal bend can give two positions the same projection. A tie does not count. The [tests](../tests/test_wall_cases.py) check every reachable pair position before that reversal, removing helpers and the time limit. With the bay sealed, neither robot can arrive. With it open, every possible first reversal keeps one robot in the bay for the entire tick while the other moves out of the entrance. Under POGEMA's `block_both` rule a robot cannot enter another's just-vacated cell. Any blocked command can be replaced by a wait for this position-only search.

A clean pair completion requires all four arrivals and zero blocked commands from A and B. It necessarily includes a hold in the bay. A clean team completion additionally requires zero blocks from C and D. The commands reaching the simulator determine these scores. A wait converted from an attempted wall move can satisfy them. Inspect the actor's original proposals separately to assess whether it selected a wait itself.

All 64 feasibility tapes complete in POGEMA within the 24-tick horizon with zero blocks. The reference schedule lets the helpers retire, sends A into the bay, waits until B clears the entrance and releases A. Those schedules establish feasibility. Either A or B can yield during evaluation.

## What is held out

The eight shapes are distinct even after allowing translations, rotations and reflections. None matches the original conflict fixtures, older bay transfer fixtures, 24 practice assignments or training and validation shelf maps. At reset, neither focal robot's full local observation matches any robot's reset observation on the 24 practice assignments. Parts of these views and later observations may still recur. Visibility, bend length, destination direction, helper positions and starting distance vary together. The suite tests transfer to these eight assignments and cannot isolate the effect of any one map property.

## Verify without a learned policy

Use the [Linux CPU environment](reproduce.md) from the project root.

```bash
python -m pytest -q tests/test_wall_cases.py
python scripts/wall_cases.py
```

The script emits the feasibility trajectories, aggregate counts and a SHA-256 digest of the ordered boards, assignments and commands. The test pins this digest before evaluating the trained policies.

```text
fdaa2dc2df2ffcdf430174c5228cc91daa6300fb6a5b9b10fc0a068b97504136
```
