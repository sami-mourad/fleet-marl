# Retirement study design

This is a local follow-up to the [collapse investigation](ablation.md). Early exploratory runs on seeds 10–12 screened residual scales, centering, Adam state and a soft upper bound. Based on that screen, choose a residual multiplier of 0.02, action mean centering and a reset of Adam at the switch. Treat the six previous seeds as development data. Reserve seeds 16–21 for the new from-initialization comparison. Leave the secondary test split closed.

## Questions fixed for the comparison

1. Does the intervention rescue training when applied to the existing 512 checkpoint? Compare control and anchor on seeds 10–15 at updates 1,200 and 2,400. Test reset alone, small centered mixer alone, potential alone, undiscounted active count plus potential, removing centering and keeping Adam moments through 1,200. All runs use live collection. Confirm matched replay indices and compare unchanged controls to the original runs through 1,200.
2. Can the network learn from scratch? Compare anchor against a fresh original learner on seeds 16–21 through 2,400 without any switch. Report all seeds. Use a fixed endpoint even if an earlier checkpoint is stronger.
3. Is the one-step failure resolved? Repeat the 256 unobstructed finish-versus-wait starts with still peers, counting negative target gaps and actual greedy goal entries. Also score full team completion on the same 100 validation and 100 fresh training-layout starts per seed used previously. Six policies sharing 100 starts are six training replicates.
4. Can it resolve resource conflicts? Run the 16 scripted geometries from the conflict suite, eight variants each of a shared crossing and a passing bay. Score pair and team separately. The privileged tapes are feasibility checks only. Inspect successful cases for explicit waiting, involuntary blocking and detours. Variants are transformations of two geometries. One successful rotation does not establish robust coordination.

## Invariants

Use the original 9×9 task and 24-tick cap. Retain the exact progress-shaped reward, one-step Double-Q backup with discount 0.99, time-limit bootstrap, clipping of gradient norm at 10, Huber loss, Adam learning rate 0.0005 and target copy every 50 updates. Keep 256 FIFO episodes, 16 draws per update, four parallel worlds per collection wave, the same scenario stream and tick-based epsilon schedule. The mixer alone sees the state and static distances. No action override, communication, reward change, auxiliary loss or extra experience from the challenge maps.

Call the previous collapse repaired within the measured window only if late validation exceeds the original 512 reference at both endpoints, the sign of the average paired target gap recovers and greedy final moves recover across seeds. Report exceptions and ranges. Keep conflict transfer a separate decision. No deployment claim follows from these checks.
