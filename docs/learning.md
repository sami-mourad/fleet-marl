# Online QMIX and recovery

![A recurrent utility network acts locally while a joint critic trains on state](visuals/guides/learning.svg)

The learning question is whether a frozen greedy team can get all agents to their goals more often than uniform random actions at a declared budget. The systems question is whether the same accepted replay samples lead to the same updates and a recoverable state. A short run can pass the second test while failing the first.

## Reproduce a local run

After [setup](../README.md), choose fresh output directories. Start with a solo agent on the open board. Run four agents on a shelf layout separately. The default CPU fixture uses 120 accepted updates. Stop at an episode boundary for a separate interaction budget study.

```bash
python -m fleetbench train runs/solo --agents 1 --stage 0 --seed 7 --updates 120 --device cpu
python -m fleetbench train runs/team --agents 4 --stage 1 --seed 7 --updates 120 --checkpoint-at 37 --device cpu
python -m fleetbench train runs/resumed --agents 4 --stage 1 --seed 7 --updates 120 --resume runs/team/checkpoint-37.pt --device cpu
python -m pytest -q tests/test_learner.py
```

Use a training seed, a scenario set and a learning budget fixed before evaluation. For example, `--tick-budget 12000 --updates 1000` stops at the first completed episode reaching 12,000 unique team ticks or the update cap, whichever occurs first. The last episode can exceed the target by up to 23 ticks at the default horizon. The cap includes the initial 16 episodes. On resume both limits are absolute. Compare actual counts as well as requested limits.

### What gets measured

- `events.jsonl` records each fresh episode and each accepted update. The episode record carries its scenario seed, collector weights hash, policy version, exploration probability, retirement count, simulator and inference times. The update record carries ordered sample IDs, generations, behavior versions, input hash, valid ticks, pre-clip gradient norm, Huber loss and mean absolute temporal difference error.
- `evaluations.csv` contains per-scenario observations at the start, every 30 updates and at the end. Each snapshot includes elapsed wall time and unique training ticks. Validation uses seeds 1000–1019. One uniform random rollout per scenario uses the same starts, goals and step cap. In the random arm all agents override the actor's selected action before retirement masking. The CSV identifies the actor present during sampling. The random reference remains fixed across the learning curve.
- `training.json` records the sampling plan, counts, final validation, optional test results and state digests. Run rates include synchronous evaluation, logging and checkpoint writing. They exclude learner construction, checkpoint loading and final report generation. The elapsed clock and rates cover the current invocation. Cumulative ticks and accepted steps include work before a restart.
- Add `--heldout` **only for a locked evaluation**. This opens scenarios 2000–2019 once at the final snapshot. Stage 0 holds out starts and goals on the same board. Stages 1 and 2 also change the shelf geometry. Separate pseudorandom seeds do not guarantee unique individual start-goal pairs.

Use all-agent completion (CSR) as the primary endpoint. Individual arrivals divided by team size (ISR) can stay high after the team fails. The active cost counts one unit per live agent per tick, including the arrival tick. A timeout contributes the entire remaining active cost up to the cap. Report paired scenario outcomes within independent training seeds. Twenty scenarios sharing one policy cannot establish stability across training runs. Retain empty success counts and regressions.

## Why the greedy action is decentralized

Each agent observes a radius-two patch with three channels and one message value by default. Silence fixes the last value to zero. The local encoder also sees an embedding of the last executed action. The start token is 5. A shared 32-unit GRU produces five action utilities per agent. An episode starts with zero recurrent state. Full replay sequences restore previous actions from the same episode and unroll under the current parameters. Actions taken after retirement equal zero. Padding contributes no loss.

The mixer alone sees the board, all positions and targets, and the active mask. Let `m_i` indicate a live agent and `A` be the initial team size. Write `w_ij` and `v_j` for state-dependent softplus outputs. With `H=32`,

```text
z_j = b_j(s) + Σ_i m_i w_ij(s) Q_i / √A
Q_team = V(s) + Σ_j v_j(s) ELU(z_j) / √H
∂Q_team / ∂Q_i = m_i Σ_j v_j(s) ELU′(z_j) w_ij(s) / √(A H) ≥ 0
```

At fixed state and histories, increasing one live utility cannot decrease the team value. Replacing each action by a local maximizer therefore reaches a joint maximizer over the product of feasible action sets. This constraint says nothing about whether the learned utilities approximate good decisions. A gradient also cannot explain what would have happened under a different action in the simulator.

### Targets and update counts

The online actor chooses the next feasible actions. The target actor and target mixer evaluate them on the recorded next observations and state. The reward is the number of new arrivals divided by the initial team size. Retired agents contribute zero utility. Each valid joint tick receives one vote in the loss.

```text
a*_i = argmax_a Q_online,i(history_i[t+1], a)
y_t = reward_t + 0.99 (1 − terminal_t) Q_team,target(s[t+1], a*)
L = Σ_t valid_t Huber(Q_team,online(s[t], a[t]) − stop_gradient(y_t)) / Σ_t valid_t
```

The step cap acts as an external cutoff. A timeout bootstraps from the true final observation. If all agents also arrive on that tick, termination wins. An intrinsic deadline would require a different model of time and a different target.

The replay ring holds 256 complete episodes. After 16 episodes, every accepted step draws eight distinct resident episode IDs uniformly. Subsequent updates each follow one fresh complete episode. The exploration probability at episode start is `max(0.05, 1 − fresh_ticks / 10000)`. Adam uses a learning rate of 0.0005, global gradient norm clipping at 10, and a hard target copy every 50 accepted updates. The simulator and sampling actor stay on CPU. CUDA and XLA options move the learner, which synchronizes each update before reporting completion. Device transfers, synchronization and graph compilation can dominate small batches. Track those costs separately from quality.

## Recovery contract

A checkpoint is taken after an optimizer step with no delivery in flight. The manifest records the next episode, policy, plan and content digests. Keep the `.pt` and matching `.json` together. Use checkpoints from a trusted run. Checksums detect accidental changes and provide no publisher authentication.

One writer owns the online network, target network, Adam moments, replay bytes, replay cursor and sampler state. A logical episode ID selects slot `id % 256` and generation `id // 256`. Old IDs fail even after wraparound. Scenario and exploration generators are derived from deterministic episode keys. The only persistent random stream is the replay generator. CPU model initialization uses a private seeded context. No dropout, randomized device operations or episode fragments require additional random state.

For the two CPU runs above, the following audit checks all resumed draws and losses, then the full learner, replay, cursor and random state. The test suite also corrupts a checkpoint and changes the seed to verify rejection.

```python
import json
from pathlib import Path


def audit(folder):
    path = Path(folder)
    report = json.loads((path / "training.json").read_text())
    events = (json.loads(s) for s in (path / "events.jsonl").read_text().splitlines())
    trace = [
        (e["step"], e["ids"], e["consumed_sha256"], e["loss"])
        for e in events
        if e["kind"] == "update" and e["step"] > 37
    ]
    return report["state_sha256"], trace


full = audit("runs/team")
assert len(full[1]) == 83
assert full == audit("runs/resumed")
```

Keep software, hardware, thread settings and precision fixed for this comparison. Verify each accelerator independently. A matching CPU restart provides no evidence of cross-device numerical identity.
