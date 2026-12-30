# Five-step continuation after update 512

![A recurrent utility network acts locally while a joint critic trains on state](visuals/guides/learning.svg)

This is one exploratory follow-up to the [immediate reward diagnostic](stability-plan.md). Immediate reward regression removes all continuation value and changes the learning objective. This run asks whether using five observed rewards before bootstrapping can preserve useful greedy behavior while retaining a long-horizon target. The horizon was fixed at five for all six seeds. No horizon sweep or test-split evaluation was performed.

## Target

For each valid transition t, let m be the smaller of five and the number of valid transitions remaining in the episode. Apply the original progress shaping to each reward before summation. With γ = 0.99, use

```text
r′[t] = r[t] + γ Φ[t+1] − Φ[t]
G[t]  = Σ(j=0..m−1) γ^j r′[t+j]
        + γ^m (1 − terminal[t+m−1]) Q_target(s[t+m], a*_online[t+m])
```

The shaping terms telescope to γ^m Φ[t+m] − Φ[t]. Use the last true observation for an external timeout. If all agents finish, including on the final permitted tick, zero the continuation term. Never bootstrap across a reset or consume padded rewards.

Both recurrent networks unroll the full logged history. At the endpoint the online actor picks the greedy action for each active agent. Target utilities and the target mixer evaluate that same joint action. Retired agents remain masked. A temporary hook selects the appropriate already-computed next value and contributes γ^(m−1). The unchanged learner supplies the last γ. A unit test checks identical loss and optimizer and target state at horizon one, including a scheduled target copy.

**Off-policy bias remains.** The intervening actions come from replayed behavior policies. No importance sampling or trace correction adjusts them to the greedy policy. Extending the horizon changes both bootstrap exposure and the influence of those actions. Any difference cannot isolate bootstrap error as the sole cause.

## Matched design

Restore each shaped CPU checkpoint at update 512, including replay, its sampler, target network, online network and Adam state. Use the same 688 updates, four worlds per collection, 16 sampled episodes per update, 256 replay slots, exploration floor 0.05 and target copy every 50 updates. Each step checks sampled episode IDs against its one-step continuation. Learned actions can change subsequent episode contents and valid tick counts.

At updates 512, 720 and 1,200, evaluate without exploration on 100 validation scenarios (1000–1099) and 100 fresh starts on the training geometry (3000–3099). Six training seeds share those scenarios. Treat the seeds as the replication units.

## Reproduce

Use trusted `progress-{seed}-512` and `progress-{seed}-1200` source directories from the matched continuations. The first root supplies seeds 10–12 and the second root seeds 13–15. The output root must have fresh per-seed paths.

```bash
python -B scripts/multistep.py runs/extension runs/replication/source runs/multistep --jobs 6
python -m pytest -q tests/test_multistep.py
for seed in 10 11 12 13 14 15
do
  python -m fleetbench verify "runs/multistep/multi-$seed"
done
```

Each seed directory contains the input checkpoint and script digests, per-update sampled IDs and raw batch hashes, scenario outcomes, frozen actor weights, summary and manifest. Use `--jobs 1` to run serially.

## Recorded CPU result

| Update | Validation teams / 600 | Validation arrivals / 2,400 | Fresh teams / 600 | Fresh arrivals / 2,400 |
| ---: | ---: | ---: | ---: | ---: |
| 512 | 184 | 1,710 | 244 | 1,806 |
| 720 | 0 | 300 | 1 | 350 |
| 1,200 | 0 | 64 | 0 | 77 |

Five-step bootstrapping failed to preserve team completion on all six seeds. Final validation arrivals were 15, 15, 26, 2, 2 and 4 in seed order. All 4,128 post-fork replay draws matched their one-step references by episode ID.

The separate immediate-reward diagnostic reached 455/600 validation teams at update 1,200. A five-step return still weights a full-length continuation by 0.99⁵ ≈ 0.951, and external timeouts can shorten the span further. The outcome rules out this specific horizon change as a remedy. It does not establish that all long-horizon methods fail or that the myopic diagnostic solves the original objective.
