# Reproduce the M3 mixer comparison

![Clean yielding by seed under matched training budgets](../results/mixing.svg)

[Findings](mixing.md) · [Original plan](mixing-plan.md) · [Exploratory control](mixing-offset-plan.md) · [Replay](../results/mixing.html)

## Check the source and tables

The [source release](preview.md) includes the layouts, published tables and viewer. The original model archives remain separate. With the [pinned CPU environment](reproduce.md) use the following commands from the source root to run the tests and rebuild the figure without the original weights.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q tests/test_mixing*.py
mkdir -p runs
python scripts/mixing_plot.py results runs/mixing.svg
cmp results/mixing.svg runs/mixing.svg
```

## Train the two primary arms

Run from the source root with the same single-thread environment. The study used six concurrent single-thread CPU processes. Use fewer jobs if memory is limited. A one-seed smoke run accepts `--seeds 16` on both training and evaluation. The aggregate report requires all six seeds. Use a new directory each time.

```bash
set -eu
out=runs/mix
python scripts/mixing_train.py "$out" --jobs 6
python scripts/mixing_eval.py "$out" --jobs 4
python scripts/mixing_report.py "$out" --replay --build "$out/primary"
for f in mixing.csv mixing-paired.csv mixing.json; do
  cmp "results/$f" "$out/primary/$f"
done
```

The original `mask` exploration rule is applied during collection, replay bootstrap and evaluation. The [training script](../scripts/mixing_train.py) records the complete update sequence. `actor-2400.pt` and `actor-2912.pt` are evaluation weights. Retraining starts from initialization. The optional `--archive` comparison against the historical wall weights requires a separate archive outside this release.

## Reproduce the exploratory control

Use the same `out` directory after the primary fits finish. The control records the matching QMIX manifest and trains from scratch at the same budget. The combined replay, figure and reset probe require this arm.

```bash
python scripts/mixing_offset.py "$out" --jobs 6
python scripts/mixing_report.py "$out" --offset --replay --build "$out/combined"
python scripts/mixing_reset.py "$out" --build "$out/combined/mixing-reset.csv"
python scripts/mixing_view.py "$out" "$out/combined/mixing.html"
python scripts/mixing_plot.py "$out/combined" "$out/combined/mixing.svg"
for f in mixing.csv mixing-paired.csv mixing.json mixing-offset.csv mixing-offset-totals.csv \
         mixing-reset.csv mixing.svg mixing.html; do
  cmp "results/$f" "$out/combined/$f"
done
```

Use `--build` on fresh runs. The [primary cost table](../results/mixing-cost.csv) and [offset cost table](../results/mixing-offset-cost.csv) include elapsed times. Retraining will change those values. Data and actor digests target the pinned CPU stack. Investigate deviations at the first mismatched draw, batch or actor hash.

## Read the files

- [Primary totals](../results/mixing.csv) and [offset totals](../results/mixing-offset-totals.csv) are counts by checkpoint, arm, seed and group. `new` is the locked M3 set. `prior` is the previous eight wall layouts. Each set's individual layout rows repeat its data. Exclude those rows when aggregating a group. Blank fields do not apply to that task.
- [Primary pairs](../results/mixing-paired.csv) match the same case key within a training seed. `seed=all` pools those case pairs. `net` and `delta_pp` are QMIX minus VDN. [The summary](../results/mixing.json) gives exact paired and leave-one-out analyses.
- [Offset comparisons](../results/mixing-offset.csv) give the reference arm minus the exploratory sum with learned state value. `both` and `neither` count agreement on a binary metric.
- [Initial observations](../results/mixing-reset.csv) use only the two passing agents before the first action in each M3 case. `legal_max_below_mean` counts decisions where even the best legal action scores below the mean of all five outputs.
- In conflict rows, decision, wait and wall counts refer to A and B. `all_blocks` covers all four robots. In ordinary validation those counts cover all four robots. `yield_clean` requires a sheltered reversal, all arrivals and no pair blocks. `unaided` adds no wall proposal by either passing robot during the entire episode. `clean_native_hold` requires an unmasked wait by the sheltered agent at passage.
