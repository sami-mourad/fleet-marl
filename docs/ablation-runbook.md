# Run and audit the local collapse experiments

![How clean navigation changes as training continues](../results/collapse.svg)

**Historical archive checks.** The archive checks below require the original evidence files and matching manifest, which are outside the [source release](preview.md). The study code and summary tables are included.

Use the [Linux CPU worker](reproduce.md) with Torch 2.16.0+cpu. No Ray session, accelerator, telemetry service or network access is needed for these experiments once dependencies are installed. Set OMP_NUM_THREADS, OPENBLAS_NUM_THREADS and MKL_NUM_THREADS to 1. The Python launchers also use one Torch thread per worker. The scripts refuse to overwrite prior runs.

## Audit the original archives

With the original source, `fleet-marl-collapse-evidence.zip` and historical checksums, verify both archives against trusted hashes before loading checkpoints. The evidence ZIP is self-contained for this audit. Starting from the download folder on Linux, run the following in the installed environment.

```bash
grep -E '  fleet-marl(-collapse-evidence)?\.zip$' SHA256SUMS | sha256sum -c -
python -m zipfile -e fleet-marl.zip check
python -m zipfile -e fleet-marl-collapse-evidence.zip check
cd check/fleet-marl
python scripts/ablation_report.py ../collapse-evidence
python scripts/collapse_plot.py ../recreated.svg
cmp results/collapse.svg ../recreated.svg
```

The audit reads 102 training runs or branches, including repeated controls, and reconstructs 1,110 evaluation rows. It checks ordered scenario counts, per-run manifests, selected source and policy hashes, replay-draw pairing, original continuation updates, and the two-action continuation decomposition. The archive includes 18 original or repeated source checkpoints and five mechanism studies in addition to those 102 runs. The route and override receipts inherit the generic module command from the shared recorder. Use the exact script invocations below. Intermediate paths in recorded commands describe the original host layout. Hashes detect changed files and cannot authenticate their origin.

## Shortest controlled rerun

From the extracted source folder, repeat only one seed against the existing 512 and 1,200 checkpoint pair in a new directory. The control must finish first to supply the recorded stream. This command handles the dependency. Each arm makes 688 real updates.

```bash
python scripts/ablate.py ../collapse-evidence/m1plus/extension runs/first \
  --seeds 10 --arms control static fixed_target fixed_off --jobs 2
```

Compare `result.json` in each child. `fixed_target` and `fixed_off` use identical baseline trajectories with one target or reward change. `static` resamples the original 256 episodes with the same relative draw positions. Every checkpoint evaluation logs scenario-level outcomes. Sampled minibatch statistics are saved separately from the 32-episode fixed-history probe. For a fast inference-only diagnostic, rerun the two [route checks](route-drift.md) using the supplied extension folder.

## Full experiment

Start with a new root. Rebuild all six sources below or reuse the two supplied source directories and change the destination for all subsequent runs. Seeds 10–12 came from the previous extension experiment. The stronger interventions, three additional training seeds and one-step comparisons were exploratory. Avoid a second look at the secondary split.

```bash
set -eu
root=runs/local-collapse
a="$root/m1plus/extension"
b="$root/replication/source"
for seed in 10 11 12 13 14 15
do
  if [ "$seed" -le 12 ]; then source_dir="$a"; else source_dir="$b"; fi
  stem="$source_dir/progress-$seed"
  python scripts/qmix_probe.py "$stem-512" --seed "$seed" --steps 512 --worlds 4 \
    --batch 16 --arm progress --eval-n 100 --save
  python scripts/qmix_probe.py "$stem-1200" --seed "$seed" --steps 1200 --worlds 4 \
    --batch 16 --arm progress --eval-n 100 --save --resume "$stem-512/checkpoint.pt"
done
for seed in 10 11 12
do
  stem="$a/base-$seed"
  python scripts/qmix_probe.py "$stem-512" --seed "$seed" --steps 512 --worlds 4 \
    --batch 16 --arm base --eval-n 100 --save
  python scripts/qmix_probe.py "$stem-1200" --seed "$seed" --steps 1200 --worlds 4 \
    --batch 16 --arm base --eval-n 100 --save --resume "$stem-512/checkpoint.pt"
done
python scripts/ablate.py "$a" "$root/causes" --jobs 3
python scripts/stability.py "$a" "$root/stability" --seeds 10 11 12 \
  --arms plain weaker original stronger immediate tenth_lr --jobs 3
python scripts/stability.py "$b" "$root/stability" --seeds 13 14 15 \
  --arms continue immediate tenth_lr --jobs 3
python scripts/tape_control.py "$a" "$root/causes" "$root/tape" --jobs 3
python scripts/consistent_discount.py "$a" "$root/causes" "$root/discount" --jobs 3
python scripts/center.py "$root/centering" --jobs 3
python scripts/multistep.py "$a" "$b" "$root/multistep" --jobs 3
python scripts/route_drift.py "$a" "$root/mechanism/routes"
python scripts/finish_override.py "$a" "$root/mechanism/finish"
python scripts/finish_probe.py "$a" "$root/mechanism/paired"
python scripts/finish_probe.py "$b" "$root/mechanism/paired-new" --seeds 13 14 15
python scripts/mixer_effect.py "$a" "$b" "$root/mechanism/mixer"
python scripts/ablation_report.py "$root" --build "$root/rebuilt"
```

### Interpretation boundaries

* Original vs fixed replay means the same relative samples in different eligible pools. There is no new data in the static arm. Retention enlarges the sampling universe. Live branches share the scenario and exploration plan but can change realized state sequences. The behavior-only arm freezes the actor version and uses a chronological buffer for the sampled data.
* Fixed-input continuations reproduce every raw batch. The tape controls halve or remove the continuation multiplier, keeping the shaping reward unchanged. The consistent-discount controls also change the potential coefficient. In the tape directories, fixed-history value metrics use the original one-step definition for comparison, regardless of the modified loss.
* Every tested actor uses the same decentralized execution interface. The hybrid final-move rule is evaluated separately. `center` changes the two action-utility vectors supplied during replay, leaving execution unmodified. `immediate` is a one-step reward regressor. The five-step target keeps the external-timeout bootstrap and includes intervening behavior actions with no off-policy correction.
* Each training run uses 100 greedy validation starts, repeated across seeds. Fresh evaluations use seeds 3000–3099 on the training layout. Data collection and all policy updates use the training layout only. The offline mixer combinations are sensitivity checks. They need not be reachable POGEMA states.
