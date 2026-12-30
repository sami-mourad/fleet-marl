# The late policy approaches the goal and then turns away

![A recurrent utility network acts locally while a joint critic trains on state](visuals/guides/learning.svg)

On validation, the largest actionable change between 512 and 1,200 updates was the decision **one grid move from the goal**. Replacing just that decision in the later actor raised individual arrivals from 26 to 809 out of 1,200 and complete teams from 0 to 86 out of 300. This identifies a failure during execution. It does not establish which training mechanism produced it.

We reloaded the progress-shaped QMIX actors from training seeds 10–12 and matched every saved validation scenario outcome for all six checkpoints. Each policy sees the same 100 shelf scenarios, seeds 1000–1099. The horizon is 24 ticks. Counts pool repeated scenarios and four interacting agents per team. The independent training sample is three seeds. No test split, further learning or selection occurred in this diagnostic.

## Where trajectories diverge

Distance is the static shortest-path length to the individual goal, computed **after** action selection on the validation map. A choice points toward the goal if the proposed move would shorten this distance without other agents. Actual progress accounts for walls, occupied cells and conflicting moves.

| Live behavior, original actors | 512 updates | 1,200 updates |
|---|---:|---:|
| First choices pointing toward goal | 878/1,200 | 875/1,200 |
| First moves actually closer | 826/1,200 | 843/1,200 |
| Goal chosen when starting adjacent | 22/42 | 1/42 |
| Routes reaching an adjacent decision | 874 | 805 |
| Entered goal at first such decision | 611/874 | 18/805 |
| Moved farther away at first such decision | 84/874 | 546/805 |
| Goal choices across all adjacent decisions | 943/1,555 | 26/3,863 |
| Arrived after a goal choice | 832/943 | 26/26 |
| Net distance reduction per active decision in ticks 13–24 | 630/5,142 | 365/14,133 |
| Immediate reversals after a successful move | 768/8,403 | 4,076/17,204 |
| Failures stationary for the last four ticks | 182/368 | 289/1,174 |
| Failures ending in a two-tick position cycle | 2/368 | 33/1,174 |
| Failures ending in a longer position cycle | 64/368 | 173/1,174 |

The first tick uses the same local observations, zero hidden state and start token for each checkpoint. At adjacent starts, all goal cells were initially unoccupied. The drop in first-tick goal choices shows that failure can appear before any recurrent history accumulates. On the 611 assignments that reached an adjacent decision at **both** checkpoints, eventual arrivals fell from 583 to 23. That subset conditions on policy behavior. Use the full denominators for the primary comparison.

Late windows contain only agents still active. The later policy's many failures change that population. Reversals count a move directly back to the previous cell on the tick after a successful move, among agents still active. A cycle requires at least three full consecutive repetitions of a nonconstant position pattern at the end. These signatures describe movement. They cannot prove deadlock.

## Change one execution input at a time

Each intervention starts new closed-loop episodes with frozen weights. The hidden reset supplies zero initial state every tick and retains the previous executed action. The token intervention feeds index 5 instead of that action while retaining the GRU state. The final-step rule retains both normal history inputs, then selects a cardinal move into the goal whenever the local target channel places it exactly one step away. The radius-two clipping convention keeps farther targets outside those four cells. Peers can still block the action. The collector feeds back the action actually issued to POGEMA.

| Execution mode | 512 teams /300 | 512 arrivals /1,200 | 1,200 teams /300 | 1,200 arrivals /1,200 |
|---|---:|---:|---:|---:|
| Original actor | 89 | 832 | 0 | 26 |
| Reset hidden state | 0 | 142 | 0 | 23 |
| Always use start token | 15 | 480 | 0 | 71 |
| Reset both | 0 | 187 | 0 | 10 |
| Adjacent-goal rule | 105 | 864 | 86 | 809 |

The history interventions did not recover team performance. At 1,200 updates the final-step rule changed 928 decisions, of which 792 immediately reached the goal. Team completions by seed were 7, 41 and 38. At 512 updates the corresponding counts were 39, 23 and 43. Of those earlier teams, 18 newly succeeded and two previously successful teams failed. Moving one agent changes the paths and observations of others. The rule is a diagnostic hybrid policy, and its counts must remain separate from the learned actor's score.

## Reproduction

Use the original trusted extension run directories, which include each saved checkpoint, the matching source and training receipt. Both commands require fresh output directories.

```bash
python scripts/route_drift.py runs/extension runs/routes
python scripts/finish_override.py runs/extension runs/finish
python -m fleetbench verify runs/routes
python -m fleetbench verify runs/finish
python -m pytest -q tests/test_route_drift.py
```

`routes/summary.json` contains the first decision, ticks 1–6, 7–12, 13–24 and full-episode counts. The first-decision column overlaps the 1–6 window. `routes/routes.jsonl` records each agent's live path, distances, actions and outcome tags. To count first adjacent decisions, find the first index with distance one in `distances[:-1]` and inspect the next distance. Pair by training seed, scenario and agent. `finish/cases.jsonl` gives proposed and issued actions at changed zero-based tick and agent indices with matched team outcomes. Both directories include an integrity manifest.
