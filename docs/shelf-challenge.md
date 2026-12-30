# Coordination on the familiar validation shelves

![Retirement-aware policy comparisons on ordinary navigation and conflict cases](../results/retirement.svg)

Does the team solve a conflict when the board is unchanged? This diagnostic samples ordinary four-agent start and goal assignments on the existing 9 × 9 stage-one validation layout. It selects assignments by reachability **before evaluating any policy**. This complements the [two constructed fixtures](conflicts.md). No new geometry, training data, observations or messages enter the actor.

| Family | Required behavior | Cases | Verified four-agent schedules | Mean capped cost of schedules |
|---|---|---:|---:|---:|
| Delay | Two designated agents cannot both finish at their individual minimum times. Waiting suffices for the whole team. | 32 | 32 | 32.375 |
| Detour | Even with arbitrary waits, at least one designated agent must move farther from its goal. | 32 | 32 | 31.8125 |

Every schedule finished within 24 ticks with zero blocked moves. These centrally planned tapes establish feasibility. They are neither learned policy results nor guaranteed optimal solutions.

## Two representative assignments

Capital letters mark starts, the corresponding lowercase letters goals, and hashes shelves. Rows and columns start at zero. The designated pair varies by assignment.

```text
6001 delay    6027 detour
.........     .........
..#.#.#d.     ..#.#.#a.
..#.#.#.D     ..#b#.#..
c.......a     .....C.B.
..#.#.#..     ..#.#.#..
..#.#.#..     ..#.#.#.c
..#.#B#.b     ..#.#.#D.
..#.#.#..     ..#.#A#..
.C..A....     ........d
```

For 6001, A and B both need cell (8, 5) on their fastest routes at overlapping times. A can wait for B to pass. The recorded team arrives in 12, 7, 6 and 2 ticks, compared with separate minima of 9, 7, 6 and 2. For 6027, B and C approach opposite ways in the central aisle. In the witness C first steps up into (2, 5), temporarily increasing its distance, then rejoins after B has passed. The proof requires some detour for this pair. Other schedules might choose a different agent, cell or time.

## How selection works

1. Scan integer validation seeds 6000–9999 in ascending order, stopping once both quotas are full. Draw eight distinct free cells with the simulator adapter's generator. Compute exact static shortest distances by breadth-first search. This uses the validation geometry throughout.
2. For each of the six unordered pairs, remove the two other agents. Search the finite graph of simultaneous position pairs. First require every active agent to take a distance-decreasing step each tick. Such a path is necessary and sufficient for both to attain their own minima in this relaxed problem. Disallow simultaneous entry into the same cell and movement into a cell occupied at tick start. Remove an agent after it arrives.
3. If the strict search fails, search again with arbitrary waits. The grid has only cardinal unit moves and waits. A change of position on this grid changes static distance by exactly one. Thus the second search covers every trajectory without a distance increase. A blocked move can be replaced by waiting. Failure even after removing the other two agents certifies necessity in the full problem. Prefer the lexicographically first detour certificate, otherwise use the first delay certificate. The independent test implementation uses Floyd–Warshall distances and recursion over decreasing summed distance.
4. Construct a full schedule by trying agent priority orders and searching over position and time with reserved cells. For a delay case, forbid distance increases for **all four** agents. Skip a seed if this planner finds no witness. A failed planning attempt leaves feasibility unresolved. Accept only schedules that replay through POGEMA with matching starts, goals, issued actions, arrivals, collision rules and the expected delay or detour.
5. Keep the first 32 witnesses for each category. The delay quota filled at seed 6078 after 36 candidates, four lacking a suitable schedule. The detour quota filled at 7703 after 53 candidates, 21 lacking a schedule. Further delay assignments after that category filled were not considered for scheduling.

The test suite locks the selected list, including action tapes, with a SHA-256 digest of sorted compact JSON. The expected digest is `33544413c9d3180b2db77c3b8485ac88a9cdd3444efd0413095ae3d0fd03cec1`. The study estimates performance conditional on these verified assignments. The quotas, pair criterion and priority planner bias the sample. Do not infer the frequency of conflicts, compare groups as though matched for trip length, or treat the 64 assignments as independent training runs.

## Reproduce

```bash
python -m pytest -q tests/test_shelf_challenge.py
python scripts/shelf_challenge.py
python scripts/shelf_challenge.py --actor runs/extension/progress-10-512
```

`generate()` returns the ordered 64 records. Each includes the validation seed, zero-based pair IDs, individual minima, reachability results, witness actions and arrival ticks. `verify(cases)` reruns the certificates and plays the schedules. `evaluate(actor, cases)` uses the same seeds with local observations, previous executed actions, recurrent state and greedy action selection. The actor receives no plan, pair labels, positions of unseen agents or global routing information. The test suite removes the witness data and checks identical actor outcomes.

Report designated-pair and whole-team completions out of 32 in each group. Individual arrivals count all 128 assignments per family. A distance increase in a failed trajectory counts as a detour but provides no evidence of successful coordination. The pair cost in excess of static minima and total capped cost charge 24 ticks for each failure. Keep the time cap, active movement counts and blocked attempts visible alongside completions.
