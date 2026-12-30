# Reproduce the pre-M2 studies

![An interrupted learner and a continuous run must agree after recovery](visuals/guides/recovery.svg)

**Historical archive checks.** The archive checks below require the original evidence files and matching manifest, which are outside the [source release](preview.md). The study code and summary tables are included.

Use the [Linux CPU setup](reproduce.md), one Torch thread per process and new output directories. Set OMP_NUM_THREADS, MKL_NUM_THREADS and OPENBLAS_NUM_THREADS to 1. For accelerator trials start with [the bounded runbook](systems.md). Commands below are independent studies. The full rerun is deliberately outside the short Colab path.

## Audit the original archives

Put the source and two evidence archives beside SHA256SUMS. Verify them before loading any models. Only inspect checkpoints from a trusted origin. From the parent directory run the following.

```bash
sha256sum -c SHA256SUMS
python -m zipfile -e fleet-marl.zip fresh
python -m zipfile -e fleet-marl-followup-evidence.zip fresh
cd fresh/fleet-marl
python scripts/evidence.py ../m1plus
python scripts/collapse.py ../m1plus/extension ../m1plus/collapse --verify
python scripts/crossover.py ../m1plus/crossover --verify
python scripts/latency.py ../m1plus/latency --verify
python scripts/guard.py ../m1plus/guard --verify
```

The original archive covers M0–M1. Audit that separately using [the original commands](reproduce.md). The follow-up archive contains the 64 manifested runs plus route and stress records covered by the archive checksum. The aggregate checker verifies their file manifests, recorded source hashes where available, the committed scores, initial learner matches, seed-10 restart equivalence, exported actor digests and viewer reconstruction. It loads trusted checkpoints with `weights_only=True`. The browser report works offline once opened locally. To generate a separate copy, use `python scripts/evidence.py ../m1plus --build another-report`. This audit checks the delivered experiment against the committed release. A new experiment will have different timestamps and file hashes.

## Regenerate the learning comparisons

Make a new tree. Recreate the team checkpoints as described in the [paired diagnosis](team-diagnosis.md). The following loop includes those checkpoint commands. To generate the original route and action-noise controls, use that guide with the saved baseline results as `--reference`. Keep these checks separate from the original held-out evaluation.

```bash
set -eu
out=runs/pre-m2
for seed in 7 8 9
do
  python -m fleetbench train "$out/diagnosis/train-$seed" --agents 4 --stage 1 \
    --seed "$seed" --tick-budget 12000 --updates 1000 --checkpoint-at 485
  for arm in base fast slow scaled progress
  do
    python scripts/qmix_probe.py "$out/learning/$arm-$seed" --seed "$seed" --arm "$arm" \
      --steps 485 --eval-n 100 --diagnose
  done
  python scripts/qmix_probe.py "$out/learning/recipe-$seed" --seed "$seed" --arm recipe \
    --steps 469 --batch 32 --eval-n 100 --diagnose
  for worlds in 1 4
  do
    python scripts/qmix_probe.py "$out/learning/wave$worlds-$seed" --seed "$seed" \
      --worlds "$worlds" --steps 484 --eval-n 100 --diagnose
  done
done
for seed in 10 11 12
do
  for arm in base progress
  do
    stem="$out/extension/$arm-$seed"
    python scripts/qmix_probe.py "$stem-512" --arm "$arm" --seed "$seed" --steps 512 \
      --batch 16 --worlds 4 --eval-n 100 --save
    python scripts/qmix_probe.py "$stem-1200" --arm "$arm" --seed "$seed" --steps 1200 \
      --batch 16 --worlds 4 --eval-n 100 --save --resume "$stem-512/checkpoint.pt"
  done
  python scripts/navigation.py "$out/extension/spatial-$seed-512" --seed "$seed" --steps 512
  python scripts/navigation.py "$out/extension/geometry-$seed-512" --seed "$seed" --steps 512 --no-peers
  for arm in progress spatial
  do
    python scripts/deploy.py "$out/deploy/$arm-$seed" --from-run "$out/extension/$arm-$seed-512"
  done
done
python scripts/qmix_probe.py "$out/continuity" --arm progress --seed 10 \
  --steps 1200 --batch 16 --worlds 4 --eval-n 100
python scripts/peer_check.py "$out/extension" "$out/peer"
python scripts/collapse.py "$out/extension" "$out/collapse"
```

For the software-stack comparison, rerun the three 512-step progress commands in a fresh [CPU notebook worker](../scripts/colab_setup.py) with Torch 2.9.0. Use `$out/portable/progress-$seed-512` as destination and omit `--save`. This checks validation cases, full learner digest and actor hash across versions.

The next command opens the secondary scenarios. Reserve it for a frozen comparison. The original secondary receipt inherited the shared recorder's generic module name in its command field. Use this script invocation, which is also bound by the script hash in `secondary/plan.json`.

```bash
python scripts/screen.py "$out" "$out/secondary" --report "$out/screen.json"
```

## Measure the runtime independently

Use new directories with writable Linux shared memory for the PS runs. Keep original trials and the balanced retest separate. The crossover measures live collection and the two replay studies apply synthetic delays.

```bash
python scripts/budget.py runs/calibration --device cpu --seconds 90
python scripts/pipeline.py runs/k4 --seeds 7 8 9 --waves 12
python scripts/pipeline_size.py runs/k2 --seeds 7 8 9 --waves 12 --k 2
python scripts/crossover.py runs/paired-sizes --seeds 13 14 15 16 17 --waves 12
python scripts/latency.py runs/announcements
python scripts/guard.py runs/bounded
```

For CPU performance comparisons record process affinity, concurrent load, worker startup, Torch threads, warm-up and the latency clock. The supplied trials used a shared host. Different experiment blocks can run at different speeds. Across-device numerical equality is not assumed. Do not pool repetitions of the same scenario or warm samples into independent training seeds.
