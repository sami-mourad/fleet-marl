# Run Fleet MARL v0.1.0

[Source ZIP](https://github.com/sami-mourad/fleet-marl/releases/download/v0.1.0/fleet-marl.zip) · [Checksums](https://github.com/sami-mourad/fleet-marl/releases/download/v0.1.0/SHA256SUMS) · [What is included](distribution.md) · [Results](../results/README.md)

## Read the results without training

Download both files to the same directory. Use the named ZIP for Colab because GitHub's automatic archives use a different root. A checksum verifies agreement with the trusted manifest. From an existing checkout at the release tag, use only the last command.

```bash
set -eu
sha256sum -c SHA256SUMS
python3.12 -m zipfile -e fleet-marl.zip verify
cd verify/fleet-marl
python3.12 -I -B tools/check_preview.py
```

Expect 65, 1 and 56 clean yields per 384 mixer cases. The checker reads the tables with the Python standard library. It also checks the HFO timing pairs, calibration samples, transfer counts and selected system limits. It never loads a trained model.

![A recorded pair of policies at the same starting positions](visuals/replay/paired.gif)

Open `results/mixing.html` in a browser from disk. Change the policy and step through a passing maneuver. The mask can turn a wall proposal into a different legal decision. In `results/hfo.html`, advance from cycle 18 to 19 and compare distance rank with roster identity. The HTML files carry their own example data.

## Exercise two real transport paths

Use the [pinned Linux CPU environment](reproduce.md). The benchmark writes to a new directory and checks that both paths delivered the expected work. It runs a short workload suitable for checking the installation. Use [the full protocol](transport.md) for performance comparisons.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B verify.py
python -m fleetbench bench runs/quick --arms L P --updates 12 --warmup 2
python -m fleetbench verify runs/quick
```

## Train, profile or inspect the simulator

- [Train a wall-mask policy](wall-runbook.md) or [run the paired mixer experiment](mixing-runbook.md) from initialization. These are longer CPU experiments.
- [Profile on Colab](systems.md) with the named source ZIP. Check the device and time limit before training. The measured accelerator results are from a Tesla T4.
- [Build HFO](hfo-build.md) and [run a fresh scripted matrix](hfo.md). That path needs external native build inputs and local UDP sockets.
- [Verify restart and all five transports](architecture.md#run-the-integrity-path). The hosted workflow runs these checks on Linux.

The distribution includes examples and aggregate measurements. Historical archive commands require the matching inputs under the conditions stated in each guide. The original weights and complete simulator captures are excluded.

### Rebuild the two animations

[The renderer](../tools/render_replays.py) reads recordings embedded in the local viewers. In a separate environment with Pillow 12.3 and DejaVu Sans available, run `python tools/render_replays.py`. It validates the selected examples before rendering. The GIFs are compressed visual summaries. Use the offline viewers for individual steps.
