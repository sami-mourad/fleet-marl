# Optional GPU power sampling

![Warm CPU and GPU calibration and the limits of board power measurements](visuals/guides/calibration.svg)

Use this measurement to spot sustained changes in **reported board power** during a specified workload. It cannot establish wall-plug energy, isolate one learner process, measure CPU or TPU power, or determine Colab credit consumption.

The [sampler](../scripts/power.py) uses the Python standard library in the notebook kernel. Place the context around the workload you intend to label. Keep the existing time limit on the worker and the output file outside any completed experiment directory.

```python
from scripts.power import PowerMeter

with PowerMeter(runs / "power.json", enabled=DEVICE == "cuda"):
    run_workload()
```

Here `run_workload()` represents the notebook's bounded worker command. The measurement includes everything inside the context, including idle gaps and any CPU-only phases. Keep setup outside it for a workload-only comparison. Use a new file for each capture.

## Interpret the record

* The sampler requests `uuid,power.draw` from `nvidia-smi` roughly every two seconds. Each call has a one-second timeout. A device identifier is compared in memory and omitted from the record. Multiple reported GPUs or a changed identity invalidate attribution. Disabled polling, missing tools and insufficient readings produce `status = "unknown"` with a reason and null energy.
* Each sample includes host monotonic timestamps before and after the query. Its midpoint estimates when the host observed the reading. The sensor's own averaging window and update time are unknown. [NVIDIA's power documentation](https://docs.nvidia.com/deploy/nvidia-smi/index.html#gpu-power-readings) distinguishes instantaneous and averaged board readings. A slow polling cadence can miss short bursts or repeatedly sample the same part of a periodic workload.
* For consecutive valid readings entirely inside the timed context, add `(P₁ + P₂) × (t₂ − t₁) / 2` with watts and elapsed seconds. Exclude gaps over four seconds and both intervals adjacent to a failed or unsupported query. Never fill the leading or trailing edges of the capture.
* `energy_proxy_j` is the sum over accepted intervals. `mean_power_w` divides that sum by `covered_s`. Always report `coverage_fraction`, `duration_s`, `errors`, `gap_count` and the measured workload alongside the estimate. A usable record carries `status = "partial"`. Avoid extrapolating to uncovered time. If `workload_error` is set, keep the trace as a failure diagnostic.

The polling process itself can add overhead. Compare matched workloads with polling enabled and disabled before attributing small changes to the learner. A sensor trace alone cannot establish energy savings per update. The [tests](../tests/test_power.py) use synthetic values, timing gaps, device changes and command failures. Hardware verification is still required.
