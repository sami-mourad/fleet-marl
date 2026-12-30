# Why did the four-agent teams fail?

![A recurrent utility network acts locally while a joint critic trains on state](visuals/guides/learning.svg)

**Most failed routes still fail with the other robots removed.** On the shelf validation board, the three 12,000-tick QMIX policies produced 31 arrivals in 240 route attempts. The same policies reached 33 goals in isolated worlds. None of the 60 sets of four finished, even in isolation. For these checkpoints, first investigate individual navigation. A system built around coordination alone would leave the main observed failure intact.

## Replay the same assignments

Each row uses the same 20 validation scenarios, seeds 1000–1019, with four distinct start-goal pairs per scenario. All policies had 24 ticks. We regenerated each CPU checkpoint at update 485 and matched the original learner, replay state, plan, policy and validation records. We held the weights fixed throughout. The test split stays closed.

| Policy | Team arrivals /80 | Peers hidden /80 | Isolated /80 | All four in team /20 | Arrived by tick 4 /24 eligible | Net distance gained per route |
|---|---:|---:|---:|---:|---:|---:|
| QMIX seed 7 | 7 | 9 | 10 | 0 | 2 | 0.53 |
| QMIX seed 8 | 17 | 16 | 16 | 0 | 5 | 0.24 |
| QMIX seed 9 | 7 | 7 | 7 | 0 | 3 | −0.09 |
| Uniform random | 8 | 8 | 8 | 0 | 1 | 0.38 |
| Local greedy rule | 50 | 50 | 64 | 4 | 17 | 4.43 |
| Full-map BFS | 59 | 59 | 80 | 10 | 18 | 5.28 |

The last two columns use team runs. Net gain is initial minus final shortest-path distance on the static board, including failures. Only 24 of the 80 initial distances are at most four. The random baseline shares action draws across physics conditions. The local rule moves toward the larger component of the clipped goal offset if the adjacent cell has no static wall. It tries the other axis if necessary and waits if neither helps. Ties favor the row axis. Full-map breadth-first search is a privileged route planner. All three controls ignore peer observations, so their masked runs reuse team records.

### What changes between arms?

1. **Team** uses the trained greedy actor with normal local observations and shared collision physics.
2. **Peers hidden** clears only off-center occupancy entries while keeping team physics. This changes information, including future histories. It gained six and lost five previously successful routes over the three policies.
3. **Isolated** runs an actual one-agent POGEMA world per original route using the same board, start, goal and frozen team actor. The script verifies that actions agree with the masked team until the first difference in movement and requires a peer block to explain that difference. Isolation gained three and lost two routes relative to masked teams. The two contrasts depend on the order of interventions. They cannot isolate every effect of another agent.

Across 5,278 live QMIX decisions, 1,909 attempted a static wall or boundary, 310 targeted an occupied cell, 52 contested a free cell, 927 waited and 2,080 moved. A static obstruction takes precedence, then occupancy at the start of the tick, then multiple requests. Retired agents take no further decisions and do not occupy cells. There were 118 failed routes with no movement in their final four ticks. A stationary suffix does not establish deadlock. The local rule's 14 fewer team arrivals than isolated arrivals, and BFS's deficit of 21, show that interference becomes more consequential for these stronger navigators.

## How informative is a fast arrival?

Five of the ten QMIX arrivals by tick four started one move away. Four started two moves away and one started three moves away. Seven used shortest paths. Within 24 ticks, QMIX succeeded on 23/72 assignments initially within four moves and 8/168 farther away. A fast arrival from a distant start with a short feasible detour would be more informative than a single adjacent success. Compare arrival time against initial shortest distance and include all timed-out routes.

The three training seeds share the same 80 assignments. Routes in one scenario interact. Treat these counts as a paired diagnostic, with no independent-trial significance claim. The intervention tests execution under frozen weights. It cannot distinguish poor exploration from weak credit assignment, slow optimization or overfitting during training.

## Reproduce

Run in the repository root with fresh directories. If original validation receipts are available, point `--reference` to the directory containing `team-7`, `team-8` and `team-9` instead of regenerating them.

```bash
for seed in 7 8 9; do
  python -m fleetbench train runs/reference/team-$seed --seed "$seed" --stage 1 --agents 4 --updates 1000 --tick-budget 12000 --checkpoint-at 0
  python -m fleetbench train runs/checkpoints/train-$seed --seed "$seed" --stage 1 --agents 4 --updates 1000 --tick-budget 12000 --checkpoint-at 485
done
python scripts/diagnose_team.py runs/diagnosis --reference runs/reference --trains runs/checkpoints
python -m pytest -q tests/test_team_diagnosis.py
```

The script writes `diagnosis.json` for the summary and `routes.jsonl` for 480 matched records. Each record includes positions, selected actions, block classifications, remaining distances, arrival tick and stationary suffix. Arrival ticks start at one. A missing arrival is recorded as null.

## Frozen stress test on 100 validation scenarios

We extended the same shelf board to seeds 1000–1099. This includes the original 20 scenarios. The action filter excludes only immediate moves into an observed static obstacle or boundary. It preserves wait, ignores peers and leaves the weights unchanged. The execution perturbation replaces a selected action with wait at independently sampled 5% slots. Every arm shares the tape by scenario, tick and agent. The next recurrent input always uses the executed action. Arrivals retire agents, and an injected wait on a requested wait has no effect.

| Policy | Clean arrivals | With wait perturbation | Complete teams, clean → perturbed |
|---|---:|---:|---:|
| QMIX, seeds 7–9 | 131/1,200 | 133/1,200 | 0 → 0 of 300 |
| Same policies with static wall filter | 163/1,200 | 170/1,200 | 0 → 0 of 300 |
| Local greedy rule | 219/400 | 237/400 | 18 → 23 of 100 |

The filter reduced clean blocked moves from 10,995 to 3,682 while adding only 32 arrivals. For the additional 80 scenarios the gain was 124 versus 100 arrivals out of 960. A wait can break a repeated conflict. The local rule's gain on one noise tape motivates a separate randomized yielding experiment. This result does not establish a reliable benefit from execution errors.

**Six-tick recurrent replay.** We replayed the clean unfiltered QMIX histories, keeping observations and previous executed actions fixed. Carrying hidden state across six-tick boundaries reproduced all five utilities exactly on 26,679 live decisions. Zeroing hidden state at each boundary changed 10,631 greedy choices (39.8%). The mean absolute utility changes across live decisions and actions were 0.00838, 0.01089 and 0.01773 by training seed. This is a sensitivity check on recorded inputs. It cannot predict how the alternative actions would change future observations or success in a closed loop.

```bash
python scripts/stress.py runs/stress --reference runs/reference --trains runs/checkpoints
python -m pytest -q tests/test_stress.py
```

`stress.json` contains the per-policy and per-tick audit. In `episodes.jsonl`, each of 1,400 records includes the selected and executed action arrays, zero-based noise and arrival indices, and an episode hash. Slots after retirement and padding carry zero actions.
