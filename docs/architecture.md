# Architecture

[Overview](../README.md) · [Study index](../results/README.md) · [Serving experiments](limits.md)

Fleet MARL tests three ways a result can mislead. A robot may appear to choose a legal wait only because a mask intervened. A faster runtime may deliver different data. A simulator slot may silently refer to a different player. Each experiment has its own checks.

![Separate data paths for POGEMA, transport benchmarks and the scripted HFO probe](architecture.svg)

## 1. Follow a robot through the M3 fit

**Execution.** Four robots act simultaneously on a 9 × 9 POGEMA board. The [world](../fleetbench/world.py) gives each robot three local 5 × 5 planes for obstacles, agents and the goal, plus a silent message channel. A shared [recurrent actor](../fleetbench/learner.py) uses each robot’s observation, previous executed action and own hidden state. All four use the same weights. At reset, memory starts at zero and the action token is 5.

The [selector](../scripts/wall_policy.py) ranks wait, up, down, left and right. It masks neighboring static walls for greedy choice, exploration and bootstrap. A retired robot waits. A peer can still occupy a requested cell. The simulator resolves conflicts. The [viewer](../results/mixing.html) keeps the raw first choice separate from the dispatched move. In the first example, replaying the raw move at tick 3 would hit a wall.

**Collection.** The [M3 driver](../scripts/mixing_train.py) runs independent fits in separate CPU processes. After 15 prefill episodes, one process batches actor inference over four worlds and steps each simulator individually. It refreshes weights between batches. Each episode keeps the agents in the same order, including when one finishes. A default [record](../fleetbench/world.py) holds up to 24 joint decisions and 25 frames. The final frame supports a bootstrap at an external time limit. True team termination suppresses it.

**Training only.** Each new episode after prefill triggers one update using 16 whole episodes sampled from a [256-episode replay buffer](../scripts/qmix_probe.py). The online network selects legal next actions and the target network evaluates them. The [masked update](../scripts/wall_policy.py) excludes padding from the Huber loss and copies the target every 50 updates. The learner has full state, active flags and a [route-based estimate](retirement.md) for robots still moving. These inputs never enter the actor interface.

All three methods keep the same route estimate and add a scaled correction. On live agents, QMIX learns a monotone combination of centered action scores, VDN adds them, and the [exploratory control](../scripts/mixing_offset.py) adds a learned state-only term to the sum. The [comparison](mixing.md) gives the equations, costs and limits of this intervention. The [spatial encoder](spatial.md) and [radio studies](passing-bay.md) are separate experiments. The frozen M3 actor is silent.

## 2. Change the data path and verify the work

The [runtime benchmark](../fleetbench/study.py) owns the order, seed, policy version and learner schedule. Its [transport](../fleetbench/transport.py) supports in-process arrays, Python workers with pipes, and local Ray actors. Spawned and Ray workers can also write into bounded Linux shared-memory slots. The M3 fits above use their own local replay loop.

1. The driver assigns a worker a bounded credit. Shared slots have a generation number so a late result cannot authorize reuse.
2. The worker reads frozen episodes or collects fresh ones. Returns can arrive out of order. The driver checks the request and payload, copies rows into their planned positions, then releases credit.
3. Compare ordered bytes, learner state and loss traces before comparing rates. The [negative control](decisions.md) changes a consumed action and requires both the loss and the updated actor to change. A failed round aborts. A [drained checkpoint](../fleetbench/online.py) supports restart at a completed boundary.

The [overlap experiment](pipeline.md) runs two producers while one learner updates. It freezes the next collection snapshot before the current update in both schedules. This keeps policy version lag equal. The pipeline overlaps collection with learning on one host. It leaves model layers together.

For the default record, the shared pool occupies **workers × credits per worker × maximum episodes per delivery × 41,184 bytes**. Two workers with one credit and four episodes reserve 329,472 bytes. This excludes learner memory, copies, process overhead and the Ray object store. A [guard](guard.md) can bound the slot count exactly. Its latency estimate depends on observed service time and assumed load.

## 3. Check identity and time separately in HFO

[Scripted clients](../scripts/hfo_live.py) drive a [pinned C++ simulator](hfo-build.md). The [roster adapter](hfo-roster.md) keeps all six teammate fields together under side and uniform number. The [trace audit](../scripts/hfo_report.py) compares source cycle, server receipt, action counters and observation return. Keeping a stable roster addresses a different failure from a second action reaching a busy player. The [study](hfo.md) includes a missing client and resets. HFO has no learned controller in this experiment.

## Four clocks, four decisions

| Clock | Start → stop | What it can decide |
| --- | --- | --- |
| [Delivery age](transport.md) | Submit request → verified copy and credit release | Which episode batch size and queue depth fit a 40 ms experiment. Live delivery includes rollout time. |
| [Policy age](crossover.md) | Complete the behavior snapshot → start its consuming update | Whether waiting for the rest of a batch makes a policy stale. |
| [Actor dispatch](../scripts/deploy.py) | Prepared host arrays → host action bytes | Where earlier actors exceeded a batch latency budget. Queues, sensors and the M3 selector are outside this test. |
| [HFO round trip](hfo.md) | First client dispatch → last joint reply | Whether a simulator step stalled. Check the server counters separately for acceptance. |

The **40 ms** target is a study constraint. The [serving study](limits.md) also starts a clock at scheduled capture and includes client wake-up and queueing. The [closed-loop study](catalogue.md#a-deadline-in-the-loop) counts complete slots and replaces a late decision with a wait. Their deadline counts answer different questions.

![Five transports and bounded credits](visuals/guides/transport.svg)

## Run the integrity path

Use the [Linux CPU environment](reproduce.md). Pick unused output directories. These commands exercise real training, restore and all five transport modes, including local Ray.

```bash
set -eu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RAY_USAGE_STATS_ENABLED=0
python -m fleetbench train runs/control --updates 39
python -m fleetbench train runs/resumed --updates 39 --resume runs/control/checkpoint-37.pt
python -m fleetbench verify runs/resumed --against runs/control
python -m fleetbench bench runs/paired --arms L P PS R RS --updates 4 --warmup 1
python -m fleetbench verify runs/paired
```

![Checkpoint 37 restores sampler, learner and stream state for a two-update comparison](visuals/guides/recovery.svg)
