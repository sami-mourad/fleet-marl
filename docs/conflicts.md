# Can two robots yield to each other?

![A bay maneuver and an oscillating route from the same start](visuals/replay/paired.gif)

Two hand-built layouts isolate decisions that independent shortest-path following cannot solve. Both run on the bundled POGEMA simulator with four agents, a 9 × 9 board, 24 joint ticks, radius-two observations, silent messages, `block_both` collision handling and removal on arrival. Each layout appears in four rotations and four reflected rotations. The 16 cases test orientation sensitivity. They provide only two underlying challenges and carry no population-level success estimate.

Uppercase letters mark starts and matching lowercase letters mark goals. A and B are the conflict pair, IDs 0 and 1. C and D each have an adjacent goal on the same connected board. The two helpers can finish without solving the conflict, so always read the pair result alongside individual arrivals.

```text
Crossing      Pocket swap
#########     #########
####d####     #########
####D####     #########
####B####     ###.#####
#cCA...a#     bcCA.BDda
####.####     #########
####b####     #########
#########     #########
#########     #########
```

## Why delay and detour are necessary

**Crossing.** Both shortest first moves enter the same central cell. Simultaneous attempts fail together. A robot cannot enter a cell occupied at the start of a tick, even if its occupant moves out. Consequently, the first successful entries into the intersection must be at least two ticks apart. If A enters on tick 1, B enters no earlier than tick 3. A delay is unavoidable. An explicit wait action is one way to produce it. Repeatedly issuing a blocked action also consumes time, so a mere delay does not prove intentional cooperation.

**Pocket swap.** A and B have opposite goals at the extreme ends of a single aisle. Without the one-cell bay above A's start, they cannot change order. A cannot reach the rightmost cell before B retires, and B cannot reach the leftmost cell before A retires. Simultaneous passage is also excluded by the movement rules. At least one must enter the bay, increasing its own obstacle-aware shortest distance for a tick. Waiting indefinitely or moving exclusively toward the goals cannot solve this case.

The tests independently search every reachable position pair until they find the minimum completion time or exhaust the finite graph. They remove C and D, allow waits in place of any blocked move, prevent same-destination and occupied-cell entry, and retire agents on arrival. This relaxation can only make the problem easier. All 16 variants have the expected minimum pair completion time. In the pocket family, both closing the bay and prohibiting distance-increasing moves independently make the relaxed problem infeasible. The full four-agent simulator then replays commands that meet those lower bounds.

## Feasibility checks

These hand-authored schedules use full fixture knowledge and are reported separately. In the following table, U, D, L and R are cardinal moves and a dot means wait. Each sequence ends on arrival. The harness issues only zero actions thereafter.

| Layout | A | B | C | D | Arrival ticks A, B, C, D |
|---|---|---|---|---|---|
| Crossing | `RRRR` | `..DDD` | `L` | `U` | 4, 5, 1, 1 |
| Pocket | `U..DRRRRR` | `LLLLL` | `L` | `R` | 9, 5, 1, 1 |

Witnesses complete all 16 teams with zero blocked moves. The local greedy goal rule in `scripts/diagnose_team.py` reaches 32 of 64 individual goals, all from helpers. Neither conflict agent arrives in any case. That contrast is a useful check on what a 50% individual score means here.

## Reproduce and inspect

Run from the repository root, with an existing trusted checkpoint directory for the actor command.

```bash
python -m pytest -q tests/test_conflicts.py
python scripts/conflicts.py
python scripts/conflicts.py --actor runs/extension/progress-10-512
```

`evaluate(actor)` accepts a frozen CPU actor with the usual `tick(local_obs, previous_action, hidden)` interface. Each case starts with fresh recurrent state and previous-action token 5. Every policy decision receives only its own 75 local patch values and a zero message. The policy receives no map, global position, fixture identity, route hint or witness. The simulator resolves the selected actions and the next decision sees the issued action even after a block. The separate `witnesses()` function replays the schedules through the same simulator.

Both functions return JSON-compatible `summary`, `by_family` and `cases` entries. Pair success means both conflict agents arrived. Team success requires all four. Blocked moves exclude explicit waits and inactive slots. `pair_detours` counts cases with any realized distance increase by A or B, including unsuccessful cases. Manhattan distance equals obstacle-aware graph distance to each goal on these two layouts. `pair_extra_ticks` subtracts the pair's independent shortest lengths from the pair's summed arrival costs, charging 24 ticks per failure. `mean_capped_cost` averages that same capped sum over all four agents before subtracting any baseline. Ticks are one-based, with position index 0 denoting reset. Missing arrival and junction times are null. Replaying `replay(case, result["actions"])` with the corresponding member of `fixtures()` reproduces the trajectory without calling the actor.
