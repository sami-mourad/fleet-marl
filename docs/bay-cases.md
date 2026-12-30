# Passing bays at different approach distances

![A bay maneuver and an oscillating route from the same start](visuals/replay/paired.gif)

These five assignments extend the [original pocket swap](conflicts.md) with a new bay location or approach on each map. Every case uses the same four-agent, 9 × 9 POGEMA task, 24-tick limit, radius-two local observation, silence, removal on arrival and `block_both` physics. A and B are the passing pair. They start in a one-cell-wide horizontal aisle and must reach opposite endpoints. Each aisle has a single extra cell opening directly above it.

## Locked assignments

The table gives zero-based coordinates before reflection or rotation. All starts and goals are on the listed row. A's goal is column 8 and B's is column 0. C and D are helpers with separate one-step routes. A cell in the bay is exactly one row above the listed column.

| Family | Aisle row | Bay column | Start columns A, B, C, D | Helper goals C, D | Pair visible at reset | Witness arrivals A, B, C, D |
|---|---:|---:|---|---|---|---|
| `gap1_back` | 4 | 2 | 3, 4, 2, 6 | 1, 7 | Yes | 14, 7, 1, 1 |
| `gap2_center` | 4 | 4 | 3, 5, 2, 7 | 1, 6 | Yes | 13, 8, 1, 1 |
| `gap3_back` | 4 | 1 | 2, 5, 3, 6 | 4, 7 | No | 16, 8, 1, 1 |
| `gap4_side` | 3 | 3 | 1, 5, 2, 6 | 3, 7 | No | 15, 9, 1, 1 |
| `gap6_center` | 3 | 4 | 1, 7, 3, 6 | 2, 5 | No | 17, 12, 1, 1 |

For each assignment we include the original and its left-right reflection, each rotated by 0°, 90°, 180° and 270°. The complete suite has 40 distinct assignments, with 16 initially visible and 24 initially out-of-view pairings. The last family also starts with the bay outside both agents' fields of view. No map duplicates any map in the original conflict suite. The canonical SHA-256 of the ordered assignments, geometry and commands is `783f97b5adb51e42cc8626bd5002120fd7b977144f051e2939ae243b10332fe0`.

## Necessity and feasibility

Agents cannot pass on a line because entering a cell occupied at tick start is forbidden. Both goals are extreme endpoints. Neither member of the pair can reach its goal before passing the other or leaving the line. The only exit is the bay. Entering it increases the entering robot's shortest distance by one. In both `back` cases the junction is behind A. Reaching it while respecting the original order also requires retreating one step along the aisle.

The tests search reachable pair positions after removing C and D. The search charges every realized distance increase to a shared pair budget. The minimum budgets are two increases for the back placements and one for the other three. Closing the bay removes every solution. Independent four-agent simulator replay then verifies constructive feasibility, including retirement and every selected command.

The supplied tapes send the helpers to their goals, park A in the bay, let B finish and then release A. All 40 tapes finish without a blocked move by tick 17. This intentionally simple schedule establishes feasibility with full fixture knowledge. It does not estimate optimal makespan or the performance of a decentralized actor.

## Reproduce

```bash
python -m pytest -q tests/test_bay_cases.py
python scripts/bay_cases.py
```

`fixtures()` returns an immutable tuple of `scripts.conflicts.Case` objects. The family is available as `case.family`, and `case.id` includes reflection and rotation. The CLI prints only the feasibility results. The `witness` member is for verifying feasibility and must remain unavailable to a policy. For actor experiments, record pair completions and team completions separately, per family. A helper can finish without any successful pass.

Treat orientation results as repeated measurements of five underlying assignments. Some variants share the same obstacle cells or even equivalent local observations. Approach distance changes alongside bay position, approach side and helper placement. A score difference between families cannot isolate visibility as a causal factor. These cases probe a narrow form of generalization after inspection of the original pocket task. Their results cannot establish success rates on ordinary random shelf assignments or physical traffic.
