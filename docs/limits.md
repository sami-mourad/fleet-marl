# What breaks first, the decision or its delivery?

**A controller can issue cleaner commands without getting another team home. A service can pass its p95 check while returning thousands of actions late.** These follow-ups measure each failure separately. The linked tables support arithmetic checks. The original actors, full traces and extended runners are outside this release.

[Results catalogue](catalogue.md) · [Control and timing](#m4--when-to-hold) · [Communication](#when-one-bit-helps) · [Batching](#m5--where-the-40-ms-budget-went)

## M4 · When to hold

A robot waiting in a refuge sees its only exit occupied. A scripted manager asks a frozen recurrent policy whether to wait. One manager reconsiders at every tick. The other can commit for up to eight ticks while still trying to leave at the first clear opportunity. Both evaluate the policy every tick, with no communication.

![Of 1,152 trials per controller, the two voting managers both finished 360. The eight-tick cap increased clean finishes from 120 to 149.](visuals/limits/commitment.svg)

**What changed?** In 26 of the 29 additional clean finishes, positions and rewards matched throughout the episode. Trying to step into an occupied cell and waiting can leave the same position. Only the former counts as a blocked command. A simple rule remembering the last busy exit did better still, with 218 clean finishes.

- Each controller faced six training seeds × six geometries × eight orientations × two sides × two pause durations. Only 394 of 1,152 voting trials reached the encounter. All trials count.
- A clean finish requires waiting through occupancy, forward passage, exit on the first free tick, all four arrivals within 24 ticks and no blocks by the passing pair.
- The cap change gained 29 and lost zero clean finishes, or **+2.52 percentage points**. The six-seed sign-flip reference gives a two-sided p-value of 0.125. Layouts and approaches repeat, so the effect remains exploratory.

[Controller totals](../results/limits/commitment.csv) · [Paired cap comparison](../results/limits/paired.csv)

## When one bit helps

In a separate 25 Hz experiment a scripted peer either returned to the exit or continued away. Both agents knew which exit was in question. At the fork a one-bit proposal could warn the holder of the return before arbitration. Local occupancy or a return warning could start or renew a movement veto. The same proposal logic ran above frozen policies in both simulators.

![For immediate grid returns a truthful bit raised clean reversals from zero to 192 of 192 at one slot. In HFO the effect emerged at four slots, from zero to 43 of 48.](visuals/limits/signal.svg)

On the grid, the one-slot warning worked when the choice was immediate. If the peer paused one tick **before deciding**, the holder could already have left. A four-slot wait covered both schedules even in silence, at a cost of three extra slots when the peer continued.

In native HFO, the player took several slots to move. The one-slot veto expired too soon. With a four-slot veto, silence scored **0/48**, a balanced placebo bit **21/48** and a truthful proposal **43/48**. All three finished 43 teams. Losing or revising the proposal dropped clean reversals to zero. Virtual reservations already constrained movement. This measures refused or premature bids under arbitration, with simulated messaging and scripted routes.

The chart counts assigned reversals, including two HFO cases that never initiated. Grid success requires four arrivals within 24 ticks, no passing-pair blocks and no premature holder bid. HFO requires both goals within 10 cm by tick 52, at least 1 m interpolated separation, no refused holder bid and no premature bid. Compare channels within each row.

[Channel and duration totals](../results/limits/signal.csv) · [HFO identity and timing](hfo.md)

## M5 · Where the 40 ms budget went

One warm CPU inference worker served six versions of a different frozen masked QMIX policy. Each stream replayed recorded inputs for a four-agent world at 25 Hz. The clock ran from scheduled capture to the client's receipt, including simulated age, local pipes, queueing and computation. Sensor acquisition, remote networking and actuation were outside the clock.

![At 768 fresh streams adaptive batching reached 35.10 ms p95 and 73.25 ms p99. It missed 1,280 of 46,080 deadlines. Aged inputs made all three policies miss deadlines at 384 streams.](visuals/limits/deadlines.svg)

| Controlled change | What the trace shows |
|---|---|
| Batch capacity at 384 fresh streams | Singleton inference missed 22,842 of 23,040 replies. A fixed cap of eight missed 21,864. All three cap-64 policies had zero observed misses. |
| Load doubled to 768 | Adaptive p95 was 35.10 ms, but p99 reached 73.25 ms. All 1,280 misses occurred in two of five runs. Immediate and fixed batching had zero misses with the same batch partitions. Timing variation limits attribution to the scheduler. |
| Every third wave at 384 started 25 ms old | Fixed, adaptive and immediate missed 2,112, 2,688 and 2,880 replies respectively out of 23,040 each. Only 15 ms remained for those aged requests. |
| Exposure extended at 384 fresh streams | A separate ten-second adaptive run missed 64 of 96,000 replies. All belonged to one full batch. Its last response took 40.46 ms, including 31.72 ms of queueing. |

Immediate batching serves ready requests together. Fixed batching allows a 2 ms fill window. Adaptive batching can wait up to 4 ms for small groups and shortens the wait near a deadline. All three group requests by model. Recorded observations do not respond to missed actions. These shared-batch measurements cannot establish independent failure probabilities or a safe deployment capacity.

**Operational takeaway.** Keep immediate batching as a reference. Track the number of late replies, their clustering by batch and the age of the input alongside p95.

[Latency and miss counts](../results/limits/deadlines.csv) · [Closed-loop results](catalogue.md) · [CPU and GPU calibration](calibration.md)
