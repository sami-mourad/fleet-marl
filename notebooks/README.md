# Colab and local accelerator runs

![Compare CPU and GPU optimizer updates separately from dispatch](../docs/visuals/guides/calibration.svg)

**Start with the [current runbook](../docs/systems.md).** Use [Systems](Systems.ipynb) for a capped CPU/GPU benchmark, a selected training job with dispatch profiling, or a live two-worker pipeline. Use [Scale](Scale.ipynb) to compare CPU with GPU or TPU and optionally resume a compact learner. The three workflows below preserve the original milestone checks.

Use a fresh runtime and upload **one notebook** to Colab. The first upload prompt inside the notebook expects the matching **fleet-marl.zip** release archive. It contains a single top-level `fleet-marl/` directory. A GitHub branch archive with a different directory name will fail the check. Compare the release checksum before executing code.

| Runbook | Runtime | What runs |
|---|---|---|
| [CPU](CPU.ipynb) | Linux CPU | Portable controls, replay equivalence, CPU operator trace, online restart and adaptive delivery |
| [GPU](GPU.ipynb) | NVIDIA CUDA | CPU simulation, synchronized GPU updates, allocated tensor peak, Chrome trace, paired replay and restart |
| [TPU](TPU.ipynb) | Cloud TPU | One XLA device, fixed batch of eight in the profile, compilation and fallback counters, paired replay and restart |

1. Set the flags in the first code cell before running setup. `FULL_TRANSPORT` installs Ray and adds a five-seed **CPU** comparison across all five transport arms. `LONG_TRAIN` uses 120 updates and checkpoint 37 on the selected learner. The default smoke uses six updates and checkpoint three.
2. Run the cells in order. [Setup](../scripts/colab_setup.py) builds an isolated Linux interpreter for Python 3.11–3.13. It does not change the notebook kernel. The GPU path uses the [CUDA 12.6 build of Torch 2.9.0](https://pytorch.org/get-started/previous-versions/). The TPU path pairs [Torch and PyTorch/XLA 2.9.0](https://pypi.org/project/torch-xla/2.9.0/). Keep the printed package receipt with each session.
3. Confirm `device.json` matches the requested hardware. If unavailable, the job stops. Select the CPU notebook explicitly to run a portable control. Keep GPU, TPU and CPU results in separate folders.
4. Inspect cold time, warm p50/p95/p99 and valid ticks/s. A higher batch size changes the learning problem. The sweep only measures cost. The eight-episode equivalence run stays fixed. CUDA peak allocated memory excludes other processes and driver allocations. Host RSS cannot establish TPU memory headroom. Inspect XLA compilation and `aten::` counters with the [XLA profiling guide](https://docs.pytorch.org/xla/master/learn/troubleshoot.html).
5. Use the last cell to download the evidence, even after a failure. A failed run has no completion manifest. A fresh setup requires a new session directory. Avoid overwriting measurements. Re-run only with a new output name.

## Run the same device path from a Linux shell

Select one environment per machine and verify the requested device before launching a long job.

```bash
python scripts/colab_setup.py .venv-gpu cuda
.venv-gpu/bin/python -m fleetbench profile runs/gpu --device cuda --batches 1 4 8 16 --repeats 50 --trace
.venv-gpu/bin/python -m fleetbench bench runs/gpu-pair --arms L P --device cuda --updates 12 --warmup 2
```

```bash
python scripts/colab_setup.py .venv-tpu tpu
.venv-tpu/bin/python -m fleetbench profile runs/tpu --device tpu --batches 8 --repeats 10 --trace
.venv-tpu/bin/python -m fleetbench bench runs/tpu-pair --arms L P --device tpu --updates 6 --warmup 2
```

The host runs the simulator and collectors. Device timings include input copies, finite-value checks, scalar reads, the optimizer and completion. The CPU and CUDA trace records a separate warmed update and is excluded from the rate. PyTorch/XLA uses [blocking synchronization](https://docs.pytorch.org/xla/master/learn/trace-vs-execution-time.html). Recompilations can dominate short runs. Numerical equality is tested within a device and environment. Different devices may follow different trajectories.

## Verification boundary

The CPU notebook was exercised from a clean local worker with local replacements for the Colab upload and download buttons. All three notebooks were validated and compiled as Python. An additional XLA CPU probe ran three real updates and rejected the CPU backend when asked for TPU. GPU, TPU and the hosted notebook UI still require hardware verification. For the first hosted run, keep the defaults, record any failure and verify a complete archive before increasing the budget.
