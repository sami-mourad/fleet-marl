# Can a silent robot recognize when to yield?

![Passing-bay success and ordinary navigation by policy](../results/bay.svg)

**Yes on the original passing pocket.** A hand-written local rule completed both routes in all eight orientations. The yielding robot moved aside before any blocked command, waited twice, then exited. The same rule solved only one of five additional passing-bay assignments.

This is a positive control for observability. The designer knew the original pocket geometry. The rule was never trained. It tests whether these local sensors can support the maneuver in this arrangement. It cannot tell us whether a learned policy will discover the maneuver or why training failed.

## What one robot sees

[`Rule.tick`](../scripts/bay_rule.py) processes each 76-vector independently. It uses three 5×5 images of walls, occupancy and projected goal. It ignores the message, previous action and hidden state. It has no clock, global pose, teammate rows, robot identifiers, role assignments, route plans or feasibility tapes. It infers traffic from occupancy alone, so a stationary robot can look like an approaching one.

1. Face along the larger component of the projected goal offset. Wait on a tie or missing goal.
2. In a through aisle, check the next two cells ahead. If another robot is visible along that line and there is exactly one empty single-cell side bay, step into it.
3. Inside a dead end with a sole exit perpendicular to that heading, wait while the mouth is occupied or there is traffic on the forward side of the mouth. Exit when both clear.
4. Otherwise advance if the forward cell is open and empty. Wait if blocked.

The orientation of an action follows the sensor under rotations and reflections. [Tests](../tests/test_bay_rule.py) check that symmetry, manipulate local occupancy to exercise hold and release, and compare a single decision against the same sensor in every team slot with unrelated inputs invalidated. The original eight rollouts also pass with the feasibility tapes removed.

## Results in the real simulator

All runs used four robots, radius two, a 24-tick horizon, `block_both` collisions and retirement on arrival. Each row groups eight rotations and reflections of one assignment. Individual counts include both helpers. Blocks and waits count commands from active robots over all eight runs.

| Assignment | Pair complete | Team complete | Individual arrivals | Blocks | Waits |
|---|---:|---:|---:|---:|---:|
| [Original pocket](conflicts.md) | 8/8 | 8/8 | 32/32 | 0 | 16 |
| `gap1_back` | 0/8 | 0/8 | 16/32 | 0 | 384 |
| `gap2_center` | 0/8 | 0/8 | 16/32 | 384 | 0 |
| `gap3_back` | 0/8 | 0/8 | 8/32 | 384 | 192 |
| `gap4_side` | 8/8 | 8/8 | 32/32 | 0 | 32 |
| `gap6_center` | 0/8 | 0/8 | 8/32 | 384 | 160 |
| **Additional cases only** | **8/40** | **8/40** | **80/160** | **1,152** | **768** |

In the original pocket the first robot entered on tick 1, held for ticks 2 and 3, exited on tick 4 and arrived on tick 9. Its partner arrived on tick 5. Both helpers finished on tick 1. On `gap4_side`, the other robot took the bay. Both partners finished on tick 9, again without a block.

The failures illustrate why counting blocked moves alone is misleading. On `gap1_back` both partners waited for the entire horizon without a single block. The rule cannot back up to a bay. On `gap2_center` both partners continually requested the same empty cell. On `gap3_back` a helper and a partner continually contested a cell. On `gap6_center` the rule even entered the bay, but a partner and helper were stuck contesting another cell, keeping the approach occupied.

The [additional cases](bay-cases.md) were locked before this rule was written. The designer knew their definitions. The rule was frozen before one transfer evaluation and received no adjustments afterward. The five assignments are related probes with repeated orientations. These counts give no population estimate for random warehouse traffic.

## Reproduce from the project root

The same actor interface is used for each rollout. Grouping and selection happen outside the actor.

```bash
python - <<'PY'
import hashlib
from pathlib import Path
import torch
from scripts import bay_cases, conflicts
from scripts.bay_rule import Rule

torch.set_num_threads(1)
assert hashlib.sha256(Path("scripts/bay_rule.py").read_bytes()).hexdigest() == (
    "4c68756da02b89d93ff742b8627eddbfff3cd60d1459e4d4efc3b247f16ac988"
)
assert bay_cases.fingerprint() == "783f97b5adb51e42cc8626bd5002120fd7b977144f051e2939ae243b10332fe0"
rule = Rule()
original = [c for c in conflicts.fixtures() if c.family == "pocket"]
for cases in (original, bay_cases.fixtures()):
    rows = [conflicts._rollout(c, actor=rule) for c in cases]
    for group in sorted({c.family for c in cases}):
        print(group, conflicts._summary([r for r in rows if r["family"] == group]))
    print("Total", conflicts._summary(rows))
PY
```
