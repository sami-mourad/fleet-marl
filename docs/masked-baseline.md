# Frozen masked QMIX reference

![Controlled static obstacle masking and proposal handling](../results/wall.svg)

**`pogema-qmix-mask-v1` fixes all six standard masked policies at update 2,912.** Seeds 16–21 are separate fits. Each uses the original [retirement-aware QMIX objective](retirement.md), the same 2,400 shelf updates and 512 mixed updates, and uniform exploration over legal moves. The [action comparison](walls.md) keeps the alternative exploration schedule and wait conversion available for comparison. This baseline preserves the standard treatment without choosing a winning seed.

The [RC3 lock](../results/masked-baseline-rc3.json) pins the normalized wall evidence ZIP, each serialized actor and tensor digest, the training and execution settings, and per-seed scores. The [historical lock](../results/masked-baseline.json) remains byte-identical because the 18 mixer training receipts pin its digest. Only the ZIP digest differs between the two locks. The archive contains actor weights for evaluation. Training can be reproduced from initialization using the [wall study runbook](wall-runbook.md).

## Check the published reference

This [source release](preview.md) contains both locks, six actor digests and the scores. Verify their consistency with `python -m pytest -q tests/test_freeze_mask.py tests/test_learning_release.py`. The [wall runbook](wall-runbook.md) trains fresh models.

## Historical verification with a separate archive

The following procedure is only for holders of the complete historical RC3 wall archive. That ZIP and the original weights are excluded from the source release.

Use the [Linux CPU environment](reproduce.md) and put `fleet-marl-wall-evidence.zip` next to the extracted source directory. Run these commands from the source root.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/freeze_mask.py ../fleet-marl-wall-evidence.zip
python -m pytest -q tests/test_freeze_mask.py
```

The [verifier](../scripts/freeze_mask.py) checks the ZIP digest before opening any weights, unpacks just the six masked fits and score directories temporarily and checks training receipts for all 17,472 updates. It replays 720 conflict episodes and 600 validation episodes on CPU. It compares the proposals, dispatched commands and paths from each conflict and the validation case summaries against the archive, then checks the [published counts](../results/wall.csv) and lock file. No retraining or HFO dependencies are needed. Use trusted release files. Checksums establish agreement with the pinned files.

To rebuild the record for comparison, pass `--build new-reference.json` to the same command and run `cmp results/masked-baseline-rc3.json new-reference.json`. The output path must be new. Preserve this version when introducing a new selector, training schedule or checkpoint.

## Execution contract

At each reset initialize each robot's recurrent state to zero and set its previous-action token to 5. A silent shared GRU receives three local 5×5 sensor planes, a zero message and its own action history. The [masked selector](../scripts/wall_policy.py) excludes moves into the four immediately neighboring static walls. Stay is legal. Occupied peer cells remain eligible. Choose the highest legal utility, breaking ties in stay, up, down, left, right order. Send stay for retired robots and feed the executed index back to the GRU. Applying raw argmax to the same weights creates a different policy.

| Evaluation | Teams finished | Clean yields |
|---|---:|---:|
| Ordinary validation | 560/600 | — |
| Intersection | 32/48 | — |
| Original bay | 42/48 | 28/48 |
| Earlier transfer set | 115/240 | 10/240 |
| Eight fresh layouts | 208/384 | 61/384 |

A clean yield requires all four arrivals and a change of order while one robot shelters, with no blocked commands from either passing robot. The 384 cases reuse eight layouts and their orientations across the six fits. Every clean yield on those layouts relied on at least one mask intervention by the passing pair. Only three included a highest-ranked wait by the sheltered robot at the passing tick before masking. These are simulation reference points. Reliable transfer, real-world safety and the 40 ms deployment budget remain open.

[Replay a decision](../results/walls.html) · [Review the controlled study](walls.md) · [Inspect the eight layouts](wall-cases.md)
