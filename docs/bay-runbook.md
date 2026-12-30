# Reproduce the passing-bay comparisons on CPU

![Passing-bay success and ordinary navigation by policy](../results/bay.svg)

**Historical archive checks.** The archive checks below require the original evidence files and matching manifest, which are outside the [source release](preview.md). The study code and summary tables are included.

[Findings](passing-bay.md) · [Primary protocol](bay-plan.md) · [Practice protocol](bay-practice-plan.md) · [Offline replay](../results/bays.html)

## Audit the original archives

The source ZIP includes the tables and offline viewer. Open `results/bays.html` in a local browser. Select the original pocket, seed 16, and step through the first three commands. Compare early entry, staying in the bay and the exit separately. The rule and the joint solution are reference trajectories.

For an audit, start in a download folder containing the matching source ZIP, bay evidence ZIP and SHA256SUMS. The evidence expands to about 471 MiB. Use a fresh extraction directory and load only trusted checkpoints. The checksums detect changes but cannot establish the publisher's identity.

```bash
set -eu
grep -E '  fleet-marl(-bay-evidence)?\.zip$' SHA256SUMS | sha256sum -c -
python3.12 -m zipfile -e fleet-marl.zip check
python3.12 -m zipfile -e fleet-marl-bay-evidence.zip check
cd check/fleet-marl
```

Activate the pinned [Linux CPU environment](reproduce.md) with Python 3.12 and Torch 2.16.0+cpu. Run the following in the source root. These commands compare the recorded tables with regenerated results.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
root=../bay-evidence
python scripts/bay_report.py "$root" --replay
python scripts/bay_wait.py "$root"
python scripts/bay_delay.py "$root"
python scripts/bay_plot.py results/bay.csv ../bay.svg
cmp results/bay.svg ../bay.svg
python scripts/bay_view.py "$root" ../bays.html
cmp results/bays.html ../bays.html
```

The report checks plans, manifests, parent identities, sample indices, logged training budgets, checkpoint hashes, case ordering and scores. With `--replay` it also restores the six full baseline checkpoints and reruns conflict trajectories, message delivery and final validation from saved actors. Expect 1,386 family rows, 1,500 paired rows and the silent rule summary. The other two audits check 384 wall-to-wait comparisons and 1,152 alert timing comparisons. Training itself is a separate reproduction step.

For an independent comparison to the [retirement study](retirement.md), put its ZIP in the original download folder and run these commands from `check/fleet-marl`. This archive also provides the original replay windows and frozen actors for the opening interventions.

```bash
(cd ../.. && grep '  fleet-marl-retirement-evidence.zip$' SHA256SUMS | sha256sum -c -)
python -m zipfile -e ../../fleet-marl-retirement-evidence.zip ..
old=../retirement-evidence
python scripts/bay_report.py "$root" --archive "$old"
```

The extra check compares all 14,400 control updates, snapshot digests, tick counts and original crossing and pocket trajectories. It can be combined with `--replay`.

## Try one training seed

Use a fresh directory for each run. Each model and score directory is write-once. Reduce `--jobs` to one on a memory-constrained host. The worker count controls independent fits.

```bash
out=runs/bay-one
python scripts/bay_train.py "$out" --seeds 16 --arms plain attention radio both --jobs 2
python scripts/bay_eval.py "$out" shelves --seeds 16
python scripts/bay_practice.py "$out" --seeds 16 --jobs 2
python scripts/bay_eval.py "$out" longer --seeds 16
python scripts/bay_eval.py "$out" practice --seeds 16
```

Inspect `scores/practice/plain-16/result.json` under that directory. The full audit expects every seed and both pooling controls. In Python, use `scripts.bay_eval.load(folder, step)` with a training folder as a Path, followed by `scripts.bay_eval.trials(actor, radio)` with the intended Boolean setting. The older generic deployment loader assumes the original actor architecture.

## Rebuild all runs

Use the same environment, thread settings and retirement evidence as above. The 36 fits from initialization each take 2,400 updates. The 48 continuations each take 512 more, totaling 110,976 logged updates across the experiment. All 84 training runs share six seed values. Each shelf fit has a full checkpoint. The continuation archives store the final actors, parent references and update logs.

```bash
set -eu
old=../retirement-evidence
out=runs/new-bay
python scripts/bay_prefix.py "$old" "$out/prefix"
python scripts/bay_exposure.py "$old" "$out/exposure"
python scripts/bay_train.py "$out" --jobs 3
python scripts/bay_eval.py "$out" shelves
python scripts/bay_practice.py "$out" --jobs 3
python scripts/bay_eval.py "$out" longer
python scripts/bay_eval.py "$out" practice
python scripts/bay_report.py "$out" --archive "$old" --replay --build "$out/tables"
python scripts/bay_wait.py "$out" --build "$out/tables/bay-wait.csv"
python scripts/bay_delay.py "$out" --build "$out/tables/bay-delay.csv"
for f in bay.csv bay-rule.json bay-paired.csv bay-wait.csv bay-delay.csv; do
  cmp "results/$f" "$out/tables/$f"
done
```

Exact comparisons target the measured CPU environment. Preserve any divergent outputs and check package versions, the first differing actor digest and sampled episode IDs before interpreting a discrepancy. New timing and machine records can differ.

## Read the results

- `shelves` is the initial run. `longer` continues on shelves. `practice` replaces 256 of the next 512 episodes with live encounters on related boards. The two branches start from the same saved learner, optimizer, target, replay and sampler. The [practice maps](../scripts/bay_practice.py) use trees whose static route lengths match Manhattan distance for the assigned goals.
- Every arm uses the same retirement-aware value estimate, potential, discount of 0.99, one-step Double-Q loss, target copy every 50 updates, four worlds, 256-episode FIFO and batches of 16 full episodes. Matched IDs and scenario keys allow pairing. Different policies generate different experiences and tick counts.
- Raw replay stores silent observations. The [radio adapter](../scripts/bay_policy.py) reconstructs the current heading alert at each sampled frame, including the last observation used for bootstrapping. It associates senders by visible location and excludes retired agents. The bit count covers logical broadcasts only.
- In [bay.csv](../results/bay.csv), `on` means execution as trained, including silent policies. `muted` suppresses the radio at the final checkpoint. Validation counts repeat across family rows. Use just one family per fit for validation. The five `gap` families form the transfer set. The original `pocket` and `crossing` are separate.
- In [bay-paired.csv](../results/bay-paired.csv), gains and losses count changed outcomes on matched cases. The eight orientations per seed reuse one assignment. Interpret the six fits as the training replicates. All model comparisons leave the secondary test split unused.
