# Experiment protocols and figures

The protocol records below define comparisons at the time they were set up. Their original bytes are preserved because training and replay receipts fingerprint these files. This illustrated index pairs each with its result or interpretation. The denominators describe the corresponding study.

## Collection and training

![Episode transfer from local, process or Ray workers through a checked input path](visuals/guides/transport.svg)

| Protocol | Analysis |
|---|---|
| [Validation budget](validation-plan.md) | [When complete teams arrive](findings.md) |
| [Workload extension](extension-plan.md) | [Local and accelerator measurements](scale.md) |
| [Fixed update probes](probe-plan.md) | [Four-agent failure diagnosis](team-diagnosis.md) |

## Learning over time

![Validation performance of training variants as updates accumulate](../results/collapse.svg)

| Protocol | Analysis |
|---|---|
| [Controlled collapse](ablation-plan.md) | [Why the last move fails](ablation.md) |
| [Stability](stability-plan.md) | [Late losses](collapse.md) |
| [Action centering](centering-plan.md) | [Continuation and value errors](multistep.md) |
| [Retirement](retirement-plan.md) | [Remaining agents and the value estimate](retirement.md) |

## Coordination

![Clean yields, blocked attempts and generalization in passing bays](../results/wall.svg)

| Protocol | Analysis |
|---|---|
| [Passing bay](bay-plan.md) and [matched practice](bay-practice-plan.md) | [Pocket exposure and timing](passing-bay.md) |
| [Wall actions](wall-plan.md) and [proposal credit](wall-credit-plan.md) | [Execution masks](walls.md) |
| [Mixer comparison](mixing-plan.md) and [additive correction](mixing-offset-plan.md) | [Paired effects](mixing.md) |

## Native simulation

![Two possible causes of an apparent ordering failure](visuals/guides/hfo.svg)

The [HFO protocol](hfo-plan.md) fixes the client roles and matrix. The [ordering study](hfo.md) separates reordering from action acceptance. Later [transfer experiments](catalogue.md) have different controllers and evaluation units.
