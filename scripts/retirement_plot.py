"""Offline learning curves and conflict outcomes for the six new training seeds."""

import argparse
import csv
import itertools
from pathlib import Path
from xml.sax.saxutils import escape

RESULTS = Path(__file__).resolve().parents[1] / "results"


def render():
    ink, muted, teal, red, grid = "#173539", "#476466", "#006954", "#ad3b20", "#dce8e5"
    with (RESULTS / "retirement.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["mode"] == "scratch"]
    with (RESULTS / "shelf.csv").open() as f:
        shelves = [
            r
            for r in csv.DictReader(f)
            if r["cohort"] == "scratch" and r["arm"] == "anchor" and r["step"] == "2400"
        ]
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1060" height="580" viewBox="0 0 1060 580" role="img" aria-labelledby="title desc">',
        '<title id="title">Four-agent team success under the same return objective</title>',
        '<desc id="desc">Six new training seeds. Success recovers on validation and is weakest in a one-cell passing bay.</desc>',
        '<rect width="1060" height="580" rx="14" fill="#f2f6f2"/><g font-family="DejaVu Sans, sans-serif">',
    ]

    def text(x, y, s, size=14, c=ink, bold=False, anchor="start"):
        weight = "bold" if bold else "normal"
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{c}" font-weight="{weight}" text-anchor="{anchor}">{escape(str(s))}</text>'
        )

    def line(x, y, x2, y2, c=grid, w=1):
        svg.append(f'<path d="M{x} {y} L{x2} {y2}" fill="none" stroke="{c}" stroke-width="{w}"/>')

    text(32, 36, "FLEET MARL     /     LOCAL QMIX     /     NEW SEEDS 16–21", 14, teal, True)
    text(32, 80, "Team completion recovers. Narrow corridors remain hard.", 29, ink, True)
    text(
        32,
        112,
        "Both policies train from scratch with the same reward, discount and one-step Double-Q update.",
        17,
        muted,
    )
    svg.append('<rect x="22" y="135" width="1016" height="350" rx="12" fill="white"/>')
    text(44, 170, "Validation team success", 20, ink, True)
    text(44, 196, "Same 100 starts per policy  ·  all four agents must arrive", 14, muted)
    line(565, 158, 565, 465)

    def x(t):
        return 99 + 410 * (t - 512) / 1888

    def y(pct):
        return 399 - pct * 1.72

    for pct in (0, 25, 50, 75, 100):
        line(x(512), y(pct), x(2400), y(pct))
        text(87, y(pct) + 4, f"{pct}%", 13, muted, anchor="end")
    steps = sorted({int(r["update"]) for r in rows})
    for step in steps:
        text(x(step), 422, f"{step:,}", 12, muted, anchor="middle")
    text(296, 461, "Optimizer updates", 14, muted, anchor="middle")
    for arm, col, label, baseline in [
        ("anchor", teal, "Retirement-aware", 221),
        ("control", red, "Original", 387),
    ]:
        values = [
            [int(r["val_teams"]) for r in rows if int(r["update"]) == step and r["arm"] == arm]
            for step in steps
        ]
        if any(len(v) != 6 for v in values):
            raise ValueError("missing seed")
        points = [(x(t), y(sum(v) / 6)) for t, v in zip(steps, values, strict=True)]
        for t, v in zip(steps, values, strict=True):
            line(x(t), y(min(v)), x(t), y(max(v)), col, 1.4)
        for (a, b), (c, d) in itertools.pairwise(points):
            line(a, b, c, d, col, 3)
        for a, b in points:
            svg.append(f'<circle cx="{a}" cy="{b}" r="4" fill="{col}"/>')
        text(537, baseline, f"{label}   {sum(values[-1])}/600", 14, col, True, "end")
    text(590, 170, "Conflict cases at 2,400 updates", 20, ink, True)
    text(590, 196, "Retirement-aware actor  ·  no scripted actions", 14, muted)
    final = [r for r in rows if r["update"] == "2400" and r["arm"] == "anchor"]
    labels = [
        "Shelves · delay necessary",
        "Shelves · detour necessary",
        "Crossing · shared junction",
        "Corridor · passing bay",
    ]
    values = [
        (sum(int(r["teams"]) for r in shelves if r["family"] == key), 192)
        for key in ("delay", "detour")
    ]
    values.extend(
        (sum(int(r[key + "_teams"]) for r in final), 48) for key in ("crossing", "pocket")
    )
    for i, (label, (wins, n)) in enumerate(zip(labels, values, strict=True)):
        top = 231 + i * 61
        text(590, top, label, 14, ink, True)
        text(1010, top, f"{wins}/{n}   {100 * wins / n:.1f}%", 14, ink, True, "end")
        line(590, top + 17, 1010, top + 17, grid, 12)
        line(590, top + 17, 590 + 420 * wins / n, top + 17, teal if i < 2 else "#306695", 12)
    text(590, 465, "32 shelf starts per group  ·  8 rotations/reflections per fixture", 13, muted)
    text(
        34,
        521,
        "Lines show the six-seed mean. Vertical marks show the range across training seeds.",
        15,
        ink,
        True,
    )
    text(
        34,
        551,
        "Cases repeat across seeds. All successful custom crossings and corridor swaps included at least one blocked move.",
        14,
        muted,
    )
    return "\n".join(svg + ["</g></svg>", ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.output.open("x") as f:
        f.write(render())
