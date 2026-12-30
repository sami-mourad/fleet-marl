# Fixed interaction budget follow-up

The first 120-update pilot exposed weak greedy performance, including on the open board. Its test outcomes have already been read. This follow-up uses **only validation scenarios**. It cannot establish a second independent test result.

Hold QMIX, exploration, replay and reward fixed. Run both the open solo task and the four-agent shelf task at training seeds 7, 8 and 9. Seed 7 extends the work of the short pilot and counts once. Stop at the first complete episode at or beyond 12,000 unique training ticks or at 1,000 updates. Record the actual work. A run that hits the update cap first is incomplete for this comparison. Preserve all three fits, including failures. Use final snapshots, never the most favorable interim score.

Compare final greedy completion to the same 20 seeded random rollouts per task. Show all three within-fit differences. Treat an improvement of at least two extra completions out of twenty in each fit as a reason to investigate further. Show individual arrivals as a secondary endpoint. The scenario set and random rollouts are reused across fits, so the 60 outcomes cannot be counted as independent replications. There is no deployment decision from this exercise.

Run from a checkout with the CPU dependencies installed.

```bash
for seed in 7 8 9
do
  python -m fleetbench train "runs/validation/solo-$seed" --agents 1 --stage 0 --seed "$seed" --updates 1000 --tick-budget 12000 --checkpoint-at 0
  python -m fleetbench train "runs/validation/team-$seed" --agents 4 --stage 1 --seed "$seed" --updates 1000 --tick-budget 12000 --checkpoint-at 0
done
```

## Exploratory layout control

After reading the open solo and shelf team results, cross team size with layout for a diagnostic comparison. Use the same three seeds, tick target, optimizer, evaluation scenarios and policy rule. Add four agents on the open board and one agent on shelves. Record every outcome, including all zeros. Within one team size, summarize completion and individual arrivals. Changing the board also changes sampled starts and goals. The comparison estimates the result of changing the task distribution. It cannot identify a causal effect of contention alone. This is a validation exercise with no additional held-out claim.

```bash
for seed in 7 8 9
do
  python -m fleetbench train "runs/validation/open-four-$seed" --agents 4 --stage 0 --seed "$seed" --updates 1000 --tick-budget 12000 --checkpoint-at 0
  python -m fleetbench train "runs/validation/shelf-solo-$seed" --agents 1 --stage 1 --seed "$seed" --updates 1000 --tick-budget 12000 --checkpoint-at 0
done
```
