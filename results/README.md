# Results by question

Run `python3.12 -I -B tools/check_preview.py` from the repository root for a quick consistency check. Open the linked HTML files from disk for interactive replays. [Download instructions](../docs/preview.md) · [Distribution boundaries](../docs/distribution.md)

## What did the policy learn?

![Matched POGEMA results by mixer and seed](mixing.svg)

| Question | Read | Inspect |
|---|---|---|
| Can four agents finish together? | [Initial diagnosis](../docs/team-diagnosis.md) · [Reward collapse](../docs/ablation.md) · [Retirement correction](../docs/retirement.md) | [Early controls](m0/) · [Collapse](collapse.svg) · [Conflict replay](conflicts.html) |
| Does masking teach clean yielding? | [Passing bays](../docs/passing-bay.md) · [Wall comparisons](../docs/walls.md) | [Bay replay](bays.html) · [Wall replay](walls.html) · [Counts](wall.csv) |
| Does QMIX improve over an additive critic? | [Matched design](../docs/mixing.md) · [Math](../docs/learning.md) | [Per-seed results](mixing.csv) · [Paired outcomes](mixing-paired.csv) · [Corrected sum](mixing-offset-totals.csv) · [Replay](mixing.html) |
| Does spatial attention help? | [Local representation](../docs/spatial.md) · [Refuge features](../docs/catalogue.md#spatial-attention-in-pogema) | [Timely vs clean](catalogue/attention.csv) |

## What changes when actions move a physical state?

![Wait timing versus actuation on an HFO lane](../docs/visuals/catalogue/transfer.svg)

| Question | Read | Inspect |
|---|---|---|
| Who moved and was the command accepted? | [HFO scripted diagnostics](../docs/hfo.md) | [First](hfo.csv) · [Repeat](hfo-repeat/hfo.csv) · [Identity events](hfo-swaps.csv) · [Delays](hfo-stalls.csv) · [Replay](hfo.html) |
| Can a grid decision transfer? | [Mapped decision and three actuators](../docs/catalogue.md#transfer-to-hfo) | [Paced and unpaced cohorts](catalogue/transfer.csv) |
| When does a warning or a commitment help? | [Communication and hierarchy](../docs/limits.md) · [Clearance](../docs/catalogue.md#when-to-release-a-hold) | [Maneuvers](limits/commitment.csv) · [Signals](limits/signal.csv) · [Paired futures](catalogue/hold.csv) |

## Did it meet its deadline?

![POGEMA end-to-end completion at 25 Hz on two hosts](../docs/visuals/catalogue/runtime.svg)

| Question | Read | Inspect |
|---|---|---|
| Does the transport preserve work? | [Architecture](../docs/architecture.md) · [Timing definitions](../docs/transport.md) · [Adaptive delivery](../docs/adaptation.md) | [Measurements](measurements.json) · [Offline dashboard](diagnostics.html) |
| Which hardware wins for this model? | [Paired calibration](../docs/calibration.md) · [Tiled dispatch](../docs/catalogue.md#when-a-t4-helped) | [Optimizer samples](../docs/calibration.json) · [Dispatch](catalogue/dispatch.csv) |
| What fails under load? | [Queueing limits](../docs/limits.md) · [Live grid loop](../docs/catalogue.md#a-deadline-in-the-loop) | [Concurrent requests](limits/deadlines.csv) · [Slots](catalogue/runtime.csv) · [Agreement](catalogue/agreement.json) |

The unit of replication changes across studies. A seed, a repeated layout, a paired future and a batch slot answer different questions. Read the denominators in the linked methods before comparing.
