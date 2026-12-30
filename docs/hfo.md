# M2 · Why HFO appears to reorder players and actions

![A distance-ranked slot changes identity across cycles 18 and 19](visuals/replay/crossing.gif)

[Open the crossing replay](../results/hfo.html) · [Read the test plan](hfo-plan.md) · [Build locally](hfo-build.md) · [Check the player adapter](hfo-roster.md) · [Run locally](#run-locally)

**In the synchronous crossing, the apparent identity swap came from tracking a distance rank as a permanent player.** In the asynchronous delay test, two commands for the same player could reach the server in the same cycle. The second command then made no change to the server's body-action counters. These failures require different fixes.

The reference is the [pinned build](../controls/hfo/sources.json) of Half Field Offense with full-state, high-level observations, the base team, no opponents and one local process per offensive player. A deterministic script specifies roles by registered uniform number. No neural policy was run in HFO. No failing capture from the original client was available. This isolates two mechanisms on the pinned stack. It cannot establish which one affected an earlier integration.

## 1. Identity changes even with perfect action timing

Start the [interactive replay](../results/hfo.html) with observer 7, seed 37. Between cycles 18 and 19, the nearest teammate changes from 11 to 8. Player 8 is stationary. Player 11 moves 1.00 m. Reading native slot zero as the same player's position across frames produces a fictitious **20.61 m displacement**.

| Player | Distance at cycle 18 | Distance at cycle 19 | Native rank before → after |
|---|---:|---:|---|
| 8 | 11.57 m | 10.63 m | Second → first |
| 11 | 11.49 m | 10.91 m | First → second |

The [world model and high-level extractor](hfo-roster.md) traverse players by distance to the observer. The feature vector places several teammate attributes before its position and uniform-number triples. A consumer can silently give player 8 another player's angles, position or recurrent history. Sorting only the triples leaves features misaligned.

| Controlled comparison | Consecutive visible pairs | Nearest teammate changed | Fixed roster changed |
|---|---:|---:|---:|
| Rotate in place, seed 37 | 366 | 0 | 0 |
| Move, seed 37 | 690 | 18 | 0 |
| Move, seed 61 | 690 | 10 | 0 |
| Move, seed 83 | 690 | 11 | 0 |

The moving subtotal is **39/2,070**, counting adjacent observations per observer within one trial. Each run contains 235 team decisions with two timeouts. Exclude terminal returns, reset boundaries, cycle gaps and incomplete visibility. All 2,097 fully visible in-game frames in the three standard moving runs agreed with ascending distance to within 0.0001 m. Counting across observers or repeating the same script does not create independent training seeds.

**Local fix.** Keep native ordering available. Use the [opt-in adapter](../scripts/hfo_roster.py) to reindex all six fields for each teammate together. Store history under the session, reset epoch, observer and player key of side plus uniform number. Apply the visibility and feature masks. Clear history on replacement or reset. Reject unknown or duplicate IDs. The [two-frame regression](../controls/hfo/identity-example.json) matches both live recordings exactly.

## 2. Connection order, simulation time and wall time differ

The [supervisor](../scripts/hfo_live.py) registers clients, validates the roster and uses each client's last observation cycle in its next request. It alternates issue order, collects replies on independent pipes and validates the complete joint response. After neutral warmup, all synchronous runs start policy decisions at cycle 2. The three-player script changes destinations at decision 55. A trial boundary restarts the script.

In each matrix the three reversed launches, three delayed launches, three runs with native tracing disabled and one exact repeat all reproduced the matched movement trajectory. **10/10 comparisons matched** in each matrix, including SHA-256 digests of every raw float32 observation, by side, uniform number, sequence, epoch, source and return cycle, script command and status. Worker 0 controlled number 7 in the forward run and 11 in reverse. Process indices would assign the wrong roles. All 16 complete synchronous sessions matched their counterparts in the second matrix.

| Mode in each 23-session matrix | Scripted commands traced | Receipt cycle differs from source, first / repeat | Accepted, first / repeat | Joint decisions with mixed source cycles, first / repeat |
|---|---:|---:|---:|---:|
| Synchronous, including 80 ms stalls | 7,800 | 0 / 0 | 7,800 / 7,800 | 0 / 0 |
| Asynchronous, no added stall | 360 | 0 / 0 | 360 / 360 | 0 / 0 |
| Asynchronous, 180 ms stalls | 360 | 111 / 110 | 357 / 357 | 65 / 66 |

Each asynchronous arm has 120 team decisions. The two matrices used the same machine, build, scripts and seeds with fresh processes and ports. They are repetitions of one controlled case. The 2,115 synchronous actions per matrix with native tracing disabled contribute only to public observations and timing. Warmups, internal refreshes and the missing-player fault test are excluded from server acceptance totals.

### What failed first in asynchronous mode

Player 11 sleeps before issuing decisions 10 and 32. Even though Python still waits for every reply, the server clock continues. The [first pair](../results/hfo-stalls.csv) for `async-37-180` shows what happens after the first delay.

| Script decision | Source cycle | Server receipt | Observation returned | Busy before parsing | Dash counter increment |
|---|---:|---:|---:|---|---:|
| 10, 180 ms late | 13 | 15 | 15 | No | 1 |
| 11, no delay | 15 | 15 | 16 | Yes | 0 |

The client returned the first observation before the server received that command. Both datagrams arrived. The first dash occupied the player's action for cycle 15. In [the server's player code](https://github.com/mhauskn/rcssserver/blob/82212ee4523f21038ae8263c2bb598a604a55171/src/player.cpp) the dash and turn paths check `M_command_done` before incrementing their counters.

Across both matrices, **all 12 deliberately delayed commands were accepted**. Six immediately following commands encountered a busy player and failed to increment a counter. The affected seeds changed. In the first matrix these events were split 1, 2, 0 across seeds 37, 61, 83. In the repeat the counts were 1, 0, 2. All three delayed trajectories changed on repeat. The undelayed controls matched. In the delayed arms, 63 and 67 calls returned before server receipt, respectively. Receipt, acceptance and physical displacement answer different questions.

The [audit](../scripts/hfo_report.py) joins native step windows to wire messages by player, order and full payload, including neck and view commands. It checks the matching receiver record, parser result and synchronous done marker. All clocks are monotonic on this host. Equal consecutive payloads carry no unique wire sequence, so their individual attribution assumes per-player order. Two received messages and a single counter increment remain observable regardless of that ambiguity. No missing body datagram was needed to explain these failures.

**Control rule.** Use synchronous stepping for aligned training examples. Keep asynchronous traces for stress testing. A common Python decision number cannot prove a common simulator state. Quarantine transitions with stale source cycles, mixed epochs, missing players or unacknowledged commands from any future synchronous replay. Never silently move a late action into another cycle. Asynchronous learning would need explicit time and acceptance semantics.

### Reset and missing-client controls

A time limit at cycle 116 returns the public observation at 119. The native trace records three nested refresh NOOPs, 116→117→118→119. The next timeout is observed at 233 and returns at 236. The synchronous audit reconciled **198 internal refreshes per matrix** across traced clients. One policy step spans four cycles in these cases. Store the terminal event separately and start new history before consuming the refreshed observation.

In each missing-player run the server received submissions from 7 and 8 at cycle 6. Number 11 withheld decision 4. The supervisor recorded a timeout after about 350.5 ms, with four complete joint decisions. It killed the two clients blocked inside native steps. The third exited normally. The ordinary runs ended with client status zero. The upstream launcher reports status 1 on requested SIGTERM, with the simulator logging completed result saving. All 138 UDP ports were available after the two matrices.

## Timing and limits

Timing starts immediately before the first dispatch of a joint decision and ends after collecting the last reply. It includes the deliberate sleep, local IPC, simulation, feature extraction and response handling. **This is a simulator round trip.** It excludes learned policy inference, payload delivery to a deployed controller and real network load.

| Three-client mode | Median by seed, first matrix | p95 by seed, first matrix | Above 40 ms, first / repeat |
|---|---|---|---:|
| Sync, trace on | 0.95–0.97 ms | 1.18–2.24 ms | 0/705 · 0/705 |
| Sync, trace off | 0.92–0.97 ms | 1.31–1.87 ms | 0/705 · 0/705 |
| Sync, 80 ms stalls | 1.00–1.25 ms | 2.30–2.80 ms | 24/705 · 24/705 |
| Async, no added stall | 80.41–89.72 ms | 149.58–149.86 ms | 120/120 · 120/120 |

The synchronous 80 ms condition preserves action alignment while missing the wall-clock budget on every imposed stall. Its p95 hides all 24 misses because only 3.4% of decisions are delayed. Track misses and maxima alongside percentiles. The largest delayed synchronous round trips were 82.92 and 84.63 ms. The paired trace-on minus trace-off median differences ranged from −0.019 to +0.031 ms in the first matrix. The fixed order and small sample do not support a precise tracing cost estimate. The async server advances on its own schedule even in the control. These measurements cannot certify the project's 40 ms deployment target.

## Evidence and verification

| Output | First matrix | Repeat |
|---|---|---|
| Session counts, timing, player mapping and trajectory digests | [23 records](../results/hfo.csv) | [23 records](../results/hfo-repeat/hfo.csv) |
| Every observed inversion, including controls | [196 records](../results/hfo-swaps.csv) | [197 records](../results/hfo-repeat/hfo-swaps.csv) |
| Every 180 ms stall and the same player's next action | [12 rows](../results/hfo-stalls.csv) | [12 rows](../results/hfo-repeat/hfo-stalls.csv) |

This release includes the session summaries, all observed inversions, the crossing viewer and six action pairs per matrix. The selection rule includes every intervention regardless of the following command’s outcome. Each table retains player 11's decisions 10, 11, 32 and 33 for all three delayed seeds. The wire payload column is omitted. The full 8,520-row timing tables, simulator configurations and original process logs for each matrix remain outside this release.

Run the following from the source root in the [Linux CPU environment](reproduce.md). The [ordering tests](../tests/test_hfo_report.py) check the session totals, per-run inversions, acceptance counts and both successful and failed follow-up actions. Synthetic traces exercise the checks for stale, misrouted, missing and tampered messages. Session totals cannot independently establish that every packet matched its original sender or that every synchronous step respected the return-cycle contract.

```bash
python -m pytest -q tests/test_hfo_*.py
```

For a separate audit with both complete original timing tables, set `FLEET_HFO_TABLES` to the parent of `results/hfo-timing.csv` and `results/hfo-repeat/hfo-timing.csv` before running the same tests. This additionally checks every synchronous command's acceptance, done marker, receipt and return cycle, the delayed failures and the exact projection into the two excerpts. For new measurements, use the live procedure below.

The first outer shell reported status 143 after the full recording was written. All 23 session logs, exit events and the final manifest verified. The independent repeat on a separate port range returned zero. An earlier exploratory matrix used receipt logging only and motivated the counter instrumentation in the [plan](hfo-plan.md). It is excluded from the two measured matrices.

## Run locally

Use the [Linux build recipe](hfo-build.md) to create `runs/hfo`. The reference used HFO b8b2a1d, librcsc d222758, rcssserver 82212ee and the checked [local patch](../controls/hfo/pinned.patch). The launcher needs paths without spaces, Python 3.12 with NumPy, free loopback UDP ports and fresh output directories. The matrix uses three ports per run with a stride of four. Each simulator has a private configuration directory. No hosted accelerator, extra team download or display is required.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python scripts/hfo_live.py runs/hfo/src/HFO runs/cross --seed 37 --steps 235
python scripts/hfo_view.py runs/cross runs/single-replay.html
python scripts/hfo_study.py runs/hfo runs/matrix
python scripts/hfo_report.py runs/matrix --build-root runs/hfo --write runs/new-tables
```

The report checks the raw file manifest, build, runner hashes, plan, roster, client messages and server counters. Use `--write` with a fresh directory to generate all three tables, including the full timing table, on your own machine. Keep these logs local when reviewing process and network metadata. Timings and asynchronous outcomes vary. Compare synchronous trajectory digests and acceptance first. The `matched` column covers the ten paired comparisons. Empty counter fields indicate an untraced or deliberately incomplete session. A native mismatch stops the audit. The roster view preserves legacy observations, and the script does not feed a learned actor.

## Scope

M2 tests the identity and timing contract for scripted clients. The [masked POGEMA reference](masked-baseline.md) and [first M3 comparison](mixing.md) address learned coordination on a different simulator. The [separate HFO transfer test](catalogue.md) put a frozen grid decision layer in the loop with assigned roles. No claim of learned HFO coordination, historical bug attribution or deployment readiness follows from this probe.
