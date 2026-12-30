# Why did the progress-shaped policy lose its gains?

![How clean navigation changes as training continues](../results/collapse.svg)

The four-agent learner initially reached every goal in 27, 22 and 40 of 100 validation scenarios for training seeds 10, 11 and 12. At update 1,200 each policy completed zero. This exploratory follow-up tests a specific explanation. If little exploration after update 512 led to the decline, would raising the exploration floor preserve useful greedy behavior?

## Matched continuation

For each training seed, restore the same update-512 checkpoint twice, including the target network, Adam moments, replay contents and sampling generator. The base schedule had already reached its minimum. The control keeps ε = 0.05 and its paired intervention uses ε = 0.30 from the next collection wave. Both use the same progress shaping, learning rate, 16-episode batch, target cadence, four-world collection, scenario IDs and replay draws through update 1,200. Each continuation collects 688 additional episodes and makes 688 optimizer updates. Changing actions changes the sampled trajectory contents and episode lengths. This comparison fixes counts of episodes and updates, with actual ticks recorded separately.

At each snapshot, freeze the actor and set ε = 0. Use validation starts 1000–1099 and fresh starts 3000–3099 on the training geometry. The new starts check whether failure is confined to the validation layout. Exclude padded ticks and retired agents from the action counts. A wait is an explicit no-op. A blocked move is a requested movement that did not change the agent's location.

## Recorded outcomes

Each row combines three trained policies on the same 100 scenarios per split. There are three independent training seeds. The 300 policy-scenario pairs do not provide 300 independent training replicates.

| Update | Floor | Validation teams / 300 | Arrivals / 1,200 | Active waits | Blocked | Moved | Fresh teams / 300 | Fresh arrivals / 1,200 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | Shared | 89 | 832 | 5.5% | 36.5% | 58.0% | 119 | 897 |
| 600 | 0.05 | 41 | 624 | 9.9% | 28.4% | 61.6% | 41 | 642 |
| 600 | 0.30 | 30 | 502 | 16.3% | 28.6% | 55.1% | 21 | 508 |
| 720 | 0.05 | 0 | 230 | 13.1% | 26.7% | 60.2% | 4 | 241 |
| 720 | 0.30 | 0 | 90 | 16.5% | 27.0% | 56.5% | 0 | 94 |
| 1,200 | 0.05 | 0 | 26 | 10.8% | 26.4% | 62.8% | 0 | 29 |
| 1,200 | 0.30 | 0 | 1 | 16.9% | 26.3% | 56.8% | 0 | 0 |

**More exploration failed to preserve navigation.** At 1,200 the control had 6, 16 and 4 validation arrivals by seed. The higher floor had 0, 1 and 0. During the final 100 exploratory training episodes per seed, total arrivals increased from 58 to 127 with the higher floor. A rising number of training arrivals could therefore conceal a worse frozen actor.

**The failure extends beyond validation geometry.** The training board also lost nearly all arrivals on fresh starts. At the final control snapshot, almost two in three active decisions still changed position. Waiting alone cannot account for the failure. Per-seed mean training losses over the last 100 control updates were slightly lower than over the first 100 after restart, even as arrivals fell. The control's replay distribution changes during learning, so this loss comparison cannot identify a cause.

The intervention rules out this particular exploration increase as a remedy in these runs. It leaves value drift, changes in the replay distribution and navigation errors unresolved. See [the frozen-policy analysis](route-drift.md) for the progress comparison. This study leaves the test split untouched.

## Reproduce and check

Use the project's CPU environment. The first two commands inside the loop rebuild the source checkpoints. If those run directories already exist, reuse them and start at the continuation command. Both checkpoints must come from the same trusted code and dependency versions. The recorded run used three single-threaded child processes on logical CPUs 2, 4 and 6. Use `--jobs 1` for serial execution.

```bash
for seed in 10 11 12
do
  first="runs/extension/progress-${seed}-512"
  last="runs/extension/progress-${seed}-1200"
  python -B scripts/qmix_probe.py "$first" --arm progress --seed "$seed" --steps 512 --batch 16 --worlds 4 --eval-n 100 --save
  python -B scripts/qmix_probe.py "$last" --arm progress --seed "$seed" --steps 1200 --batch 16 --worlds 4 --eval-n 100 --save --resume "$first/checkpoint.pt"
done
python -B scripts/collapse.py runs/extension runs/collapse --jobs 3
python -B scripts/collapse.py runs/extension runs/collapse --verify
python -m pytest -q tests/test_collapse.py
```

During collection the script checks all 2,064 control input hashes, losses, temporal-difference diagnostics, sample counts and replay IDs against the original continuations. All three final learner and full checkpoint state digests matched. The separate verification command checks the new manifest, recomputes scores from saved scenario records, checks paired IDs and compares the recorded control digests. Inspect `summary.json` for per-seed trajectories and each seed's JSONL for action counts, sampled IDs, ticks and losses.
