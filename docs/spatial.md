# Local spatial attention for navigation

![Follow-up results on a separate passing-bay development set with local attention](visuals/catalogue/attention.svg)

Can a shared actor use the location of nearby robots in addition to the local wall layout and goal? The comparison in `scripts/navigation.py` trains two recurrent QMIX actors. Both receive the visible wall patch and goal. One can also attend to visible teammates. Neither receives a message, teammate identity, complete map or another agent's target. A central mixer and a distance-based reward potential use global information during training. A performance change relative to the original QMIX baseline therefore combines several changes. Compare the two navigation arms directly to assess the peer channel.

## Local information and model

All coordinates are relative to the observing agent. The first component points down the grid and the second points right. A two-cell displacement along either axis has magnitude one after normalization. POGEMA clips the target displacement componentwise to the observation radius. A goal at the edge of the patch can represent several farther goals. An agent cannot reconstruct exact global distances from this input.

| Input | Discrete adapter | Continuous point interface |
|---|---|---|
| Goal | Centered displacement from the local target channel | Relative goal in the same frame and scale |
| Static points | Occupied cells in the local 5 × 5 obstacle patch | Visible samples of obstacle geometry |
| Peer points | Occupied cells in the local agent patch, excluding the center | Currently observed relative peer locations |
| Validity | Binary channel occupancy | Boolean mask per set. False entries may contain padding |

Peer movement is visible through histories of local observations. The encoder has no access to hidden simulator velocities. A missing peer contributes nothing to the current attention result. Its absence does not establish free space beyond the sensor range.

Each set has its own goal query and point projection. Given relative point `p`, the projection maps `[p₁, p₂, ‖p‖²]` into an eight-dimensional key and value. For goal query `q(g)`, each present point gets score `q(g) · k(p) / √8`. A null point has fixed score and value zero. Its contribution to the denominator is one.

```text
context = Σ_valid exp(score_i) value_i / (1 + Σ_valid exp(score_i))
```

The implementation masks padded coordinates before projection and uses a numerically stable softmax. No valid points yields exactly zero context. Reordering valid points together with their masks preserves the representation up to numerical roundoff. This invariance concerns point order. The representation retains direction and depends on the chosen coordinate frame. Duplicating a point changes its weight, so continuous obstacle sampling density needs a specification before training across sensors.

The two contexts and normalized goal produce a 32-dimensional vector. The actor combines it with the previous executed action's embedding before the 32-unit GRU and five discrete utilities. The collector and replay learner call the same encoder. Every actor sees its own local features, and the shared weights allow a single batched forward pass across agents. Soft attention allocates weight within each set. It does not establish causal attribution or guarantee collision avoidance.

## Run and ablate

```bash
python scripts/spatial.py
python -m pytest -q tests/test_spatial.py
python scripts/navigation.py runs/with-peers --seed 10 --steps 120 --eval-n 100
python scripts/navigation.py runs/without-peers --seed 10 --steps 120 --eval-n 100 --no-peers
```

The short runs exercise the training path. Compare paired seeds, actual environment ticks, active decisions, elapsed time and outcomes at equal update counts before drawing a learning conclusion. The active flags are buffers and persist in the checkpoint. For a training ablation, instantiate `Actor(task, walls=False)` or `Actor(task, peers=False)` before optimizer and target construction. A separate test-time withdrawal study can load a copy of the same actor and call `actor.spatial.peers.enabled.fill_(False)` **after** loading. Disabling attention still evaluates the projection with a masked set, so this is an information ablation and should not be reported as compute savings.

## Continuous interface boundary

`VelocityHead(actor.spatial, max_speed=0.5)` shares the encoder object with the grid actor. Its arguments are `goal, wall_xy, wall_valid, peer_xy, peer_valid`. For a batch of B observations, goals have shape [B, 2], point sets [B, N, 2] and masks [B, N]. The two sets can have different sizes, including zero. Supply finite float coordinates at valid positions, boolean masks, consistent units and matching device placement.

The demonstration maps the shared context to a two-component velocity. Its norm is bounded by the configured speed, tapering to zero at the goal. The command above uses randomly initialized parameters and one synthetic continuous input. This verifies the forward interface and parameter sharing only. The continuous head has no learned policy, dynamics, obstacle clearance guarantee or demonstrated transfer. The [later HFO test](catalogue.md) translated a frozen discrete decision through a simulator adapter. It used a different controller from this synthetic velocity example.
