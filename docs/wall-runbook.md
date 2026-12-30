# Reproduce the static wall experiment

![Controlled static obstacle masking and proposal handling](../results/wall.svg)

The [source release](preview.md) includes tables and a viewer. Generate new weights with the commands below.

[Study](walls.md) · [Decision replay](../results/walls.html) · [Primary protocol](wall-plan.md) · [Exploratory protocol](wall-credit-plan.md) · [Eight new layouts](wall-cases.md)

## Read or verify the evidence

Open `results/walls.html` in a browser for offline replay. The proposed command is the highest unmasked utility at that particular point in the actor's actual history. The executed command reaches the simulator. The map then shows the resulting transition. A blocked move counts even when its physical result resembles waiting.

From the source root with the [pinned Linux CPU environment](reproduce.md), regenerate the figure from the tables. Exact replay of archived weights needs separate evidence outside this release.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q tests/test_wall*.py
mkdir -p runs
python scripts/wall_plot.py results/wall.csv runs/wall.svg
cmp results/wall.svg runs/wall.svg
```

## Run one seed or the entire experiment

No prior checkpoints are required. Use a fresh directory for each independent reproduction. All four primary arms start at initialization. The credit diagnostic is a separate script which also runs its own evaluations. The worker count sets how many independent CPU fits or evaluations run simultaneously. Use one on a memory-constrained host.

```bash
out=runs/wall-one
python scripts/wall_train.py "$out" --seeds 16 --jobs 2
python scripts/wall_eval.py "$out" --seeds 16 --jobs 2
python scripts/wall_credit.py "$out" --seeds 16 --jobs 1
```

Inspect `runs/wall-one/scores/mask-16/2912-mask.jsonl` and the corresponding `2912-mask-val.json`. Each line of the first file contains the case, trajectory, proposals and derived measurements. For a single primary treatment, pass the same `--arms mask` argument to training and evaluation. The table audit expects all six seeds and all arms.

```bash
set -eu
out=runs/wall-complete
python scripts/wall_train.py "$out" --jobs 3
python scripts/wall_eval.py "$out" --jobs 3
python scripts/wall_credit.py "$out" --jobs 3
python scripts/wall_report.py "$out" --build "$out/tables" --replay --jobs 3
for f in wall.csv wall-layouts.csv wall-paired.csv wall-shelves.csv; do
  cmp "results/$f" "$out/tables/$f"
done
```

Identical case scores and actor hashes target the pinned CPU environment. Machine metadata, memory availability and elapsed times can vary. If results diverge, compare the first differing actor, replay indices, scenario, raw episode batch digest and consumed batch digest.

## Read the tables

- [Final outcomes](../results/wall.csv) use one row per train rule, execution rule, seed and group. The four primary actors run with all three execution rules at the last checkpoint. The exploratory credit arm runs with wait dispatch only. The [shelf table](../results/wall-shelves.csv) gives the same measures under each training rule's intended execution setting just before mixed practice.
- [Layout results](../results/wall-layouts.csv) separate the eight fresh assignments, each with eight orientations per seed. In [paired results](../results/wall-paired.csv), a gain means the alternative succeeded on a case the reference missed. Compare gains with losses and inspect variability across seeds.
- The groups are `pocket` for the original bay, `transfer` for the five previously scored assignments, `fresh` for eight new ones, `crossing` for the original intersection and `validation` for the same 100 ordinary starts per seed. Blank fields are inapplicable. Keep repeated orientations and repeated seeds separate from independent layouts.
- `team` requires four arrivals. `yield_clean` also requires the passing pair to reverse order while one shelters and neither is blocked during the episode. `all_clean_yield` also disallows helper blocks. `clean_native_hold` counts clean yields where the sheltering robot's unmasked proposal was wait at the reversal tick. `unaided` requires no static wall proposal by either passing robot throughout a clean episode. The latter is deliberately stringent for a policy trained with a mask.
- Conflict decision, proposal and intervention counts refer to A and B. `all_blocks` covers all four robots. Ordinary validation counts refer to all four. `native_holds` and `assisted_holds` are individual ticks inside the bay, including unfinished episodes. `forced_waits` includes every replacement with stay, even when a mask ranked stay highest among legal choices.
- A checkpoint's neural weights alone cannot specify the execution rule. To reproduce a deployed action, apply [the declared selector](../scripts/wall_policy.py) to the current observation, dispatch the command and feed the executed index back into the GRU. The local mask sees static neighbors only. The study uses no message channel, oracle or changing reward.
- The fresh-layout columns `both_request_mouth`, `both_wait_at_reset`, `pair_block_first_two` and `pair_traffic_episode` are post hoc counts of episodes. They use the executed commands at reset, blocks through tick two and traffic blocks at any time respectively.
