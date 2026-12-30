# From a grid decision to a moving player

**All 48 approaches passed the wait-timing check. With passive waiting, the player entered the crossing too early in 37 of them.** The experiments below separate three questions. Did the policy time its decision correctly? Did the actuator produce the intended motion? Did the system finish on time?

[Spatial attention](#spatial-attention-in-pogema) · [Transfer](#transfer-to-hfo) · [Hierarchy](#when-to-release-a-hold) · [25 Hz](#a-deadline-in-the-loop) · [Colab](#when-a-t4-helped)

These are separate follow-up experiments. Each section links to a table for checking the arithmetic. The underlying model files, extended study runners and full traces are outside this distribution. The [earlier mixer comparison](mixing.md), [scripted HFO diagnostics](hfo.md) and [calibration](calibration.md) have separate methods and reproduction instructions.

## Spatial attention in POGEMA

One agent takes a side pocket to let another pass. All four must arrive by step 24. A clean yield also requires the pair to change order with one sheltered, without a blocked move by either. A timely yield adds a wait at the crossing and an exit at the first free, uncontested opportunity.

![Five local actor variants. Attention plus refuge achieved 45 timely yields against 35 for pooling plus refuge and 41 for the recurrent baseline.](visuals/catalogue/attention.svg)

**Attention helped the comparison with explicit refuge features.** Without them it trailed pooling by four timely cases. The unchanged recurrent actor and attention with refuge both produced 56 clean yields. A gain of four timely yields over that baseline is weak evidence for deploying a more complex actor.

Each of six training seeds shared a 2,400-update prefix, followed by 512 updates per branch with matched replay draws and the same critic design. Actors saw a local 5 × 5 patch and their previous action. Refuge features encoded the nearby pocket and opening. These are 64 reused development assignments per seed, including failures to reach the pocket. Treat the six fits as the replication units. [Actor totals](../results/catalogue/attention.csv)

## Transfer to HFO

The [M2 ordering study](hfo.md) used scripted players. This separate test put a frozen POGEMA decision layer into a live **Half Field Offense simulator**. An adapter projected the other player's position onto a virtual lane. The routes and yielding role were supplied, the peer followed a script, and the yielder used a selector fitted to grid demonstrations. No HFO training took place.

![Passive waiting, braking and speed feedback yielded 11, 31 and 35 clean approaches out of 48. A separate panel shows results by starting distance.](visuals/catalogue/transfer.svg)

The decision test required waiting throughout occupancy and going at the first clear observation. A clean approach also required the correct crossing order, at least 1 m interpolated separation and both players within 0.55 m of their goals after 24 commands. Six model seeds, two player assignments and four pauses gave 48 approaches per actuator.

Passive waiting applied no thrust. In 20 failures the player kept moving and entered after the first occupied observation. Active braking recovered those 20. In the other 17 the player had already entered by the first occupied observation. Feedback also changed speed on the way in. The comparison cannot isolate speed from actuation. In a separate unpaced check with aligned headings and three starting distances, the totals were **50, 93 and 107 of 144**. The closest starts were hardest.

The transferable component was the wait decision with a supplied spatial mapping. This experiment leaves autonomous role assignment, learning a continuous action policy and physical safety untested. [Actuation and distance table](../results/catalogue/transfer.csv)

## When to release a HOLD

A higher-level gate can keep the actor in a refuge while a peer pauses. The timer renewed a four-slot wait on an occupied exit or a return warning. The clearance rule also watched competing approaches. A proposal to continue could shorten the hold. Both gates were handwritten. Six frozen actors ran with domain-specific adapters. In HFO, lane reservations could block unsafe requests.

![Matched clean pairs rose from 749 to 795 out of 1,152 locally on POGEMA and from 102 to 204 out of 288 on HFO. HFO through waits grew from 2.87 to 4.41 slots.](visuals/catalogue/hold.svg)

A pair scores only when **both** peer futures, continuing and reversing, finish without a premature bid or a blocked move by the pair. HFO also required 1 m interpolated separation and 10 cm goal tolerance. Early exits count premature departures from the refuge that the simulator allowed on the reversal branch. Wait measures extra slots after actual clearance when the peer continues.

We balanced 0, 1 and 4 extra pause slots, exact sensing or 10% occupancy-bit flips, and four simulated one-bit channels. A proposal could arrive immediately, arrive one slot late, disappear, or be revised before execution. These are controlled stresses with assigned roles. Their frequencies do not estimate real traffic.

**Freshness could not establish correctness.** With exact sensing and a revised proposal, the clearance rule scored 0/144 clean pairs on the grid and 0/36 in HFO. A gate that rejected late proposals also failed on every one of these pairs. The misleading message was still current. [Counts by gate and condition](../results/catalogue/hold.csv)

## A deadline in the loop

The host scheduled an action every 40 ms. A 32 ms dispatch cutoff substituted a wait, leaving time for application. We measured completion from the scheduled release, including wake-up delay. The 25 Hz rate describes the host. HFO advances 100 ms of simulated physics per native step.

![The local CPU run missed 135 of 20,736 POGEMA batch deadlines and the Colab CPU run missed 15. Both had p99 completion below 40 ms.](visuals/catalogue/runtime.svg)

Each POGEMA run covered six gates, 1,152 pairs per gate and two futures, or 13,824 episodes. Each batch held 16 worlds for 24 slots. The two hosts had different CPU loads, libraries and worker counts. This comparison cannot identify a faster processor.

Across the two live runs, command and position digests matched in 13,480 episodes. **13 of 6,912 pair outcomes changed.** The deadline and the quality metric need separate counters. Cutoffs and end misses can overlap. [Slot statistics](../results/catalogue/runtime.csv) · [Cross-host agreement](../results/catalogue/agreement.json)

## When a T4 helped

The Colab grid run above used CPU. A separate Colab probe timed the path from observation to returned action bytes for earlier unmasked navigation actors. It tiled 16 recorded worlds, took 96 warm calls per point and stopped each sweep at its first p95 failure.

![Spatial dispatch p95 crossed the 40 ms budget at 2,048 worlds on CPU. T4 p95 remained 6.18 ms at the largest tested load of 4,096 worlds.](visuals/catalogue/dispatch.svg)

With one world, spatial dispatch took 1.11 ms at p95 on CPU and 3.42 ms on T4. At 1,024 worlds the order reversed to 36.72 and 5.45 ms. Even the CPU pass at that size hid three late calls. The probe excludes live sensors and simulation. It gives no bound for concurrent production traffic. [Warm dispatch measurements](../results/catalogue/dispatch.csv) · [Separate optimizer calibration](calibration.md)

## Check the numbers

From the repository root, the following standard-library calculation sums all eight channel and sensing combinations. For each gate, POGEMA used six exports, eight route assignments and three pause lengths per condition. HFO used six exports, two route assignments and three pause lengths. The same grid assignments recur on both hosts. Keep the denominators separate. The table includes the timer (`fixed4`), clearance (`clear`) and its age-filtered variant (`fresh`).

```bash
python3 -I -B - <<'PY'
import csv
from collections import defaultdict

totals = defaultdict(lambda: [0, 0, 0])
with open("results/catalogue/hold.csv", newline="") as stream:
    for row in csv.DictReader(stream):
        group = row["domain"], row["host"], row["gate"]
        for i, field in enumerate(("clean_pairs", "pairs", "total_through_wait_slots")):
            totals[group][i] += int(row[field])
for group, (clean, n, delay) in sorted(totals.items()):
    print(*group, f"{clean}/{n} clean pairs, mean wait {delay/n:.2f} slots")
PY
```
