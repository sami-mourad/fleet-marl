"""Regenerate the equal-budget POGEMA comparison as a self-contained SVG."""

import argparse
import csv
from html import escape
from pathlib import Path

ARMS = ("qmix", "vdn", "offset")
NAMES = ("QMIX", "VDN", "Sum + state value")
COLORS = ("#08695f", "#b24127", "#4f49a4")
INK = "#142f39"
SOFT = "#48616a"


def draw(directory):
    values = {}
    for name in ("mixing.csv", "mixing-offset-totals.csv"):
        with (directory / name).open() as f:
            for r in csv.DictReader(f):
                if r["step"] == "2912" and r["group"] in ("new", "validation"):
                    key = r["arm"], r["group"], int(r["seed"])
                    n, metric = (64, "yield_clean") if r["group"] == "new" else (100, "team")
                    if key in values or int(r["n"]) != n:
                        raise ValueError("duplicate row or incorrect denominator")
                    values[key] = int(r[metric])
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1100 548" role="img" aria-labelledby="t d">',
        '<title id="t">Clean yields and ordinary navigation on POGEMA</title>',
        '<desc id="d">Six paired training seeds. QMIX led VDN in each pair. An exploratory additive model with a state value narrowed the gap.</desc>',
        '<g font-family="DejaVu Sans, sans-serif" fill="#142f39">',
    ]

    def box(x, y, w, h, color, r=0):
        svg.append(f'<rect x="{x}" y="{y}" width="{w:.2f}" height="{h}" rx="{r}" fill="{color}"/>')

    def text(x, y, label, size=17, color=INK, bold=False, anchor="start"):
        weight = 700 if bold else 400
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{color}" text-anchor="{anchor}">{escape(str(label))}</text>'
        )

    box(0, 0, 1100, 548, "#f5f8f8", 16)
    text(36, 40, "M3    /    POGEMA     •     2,912 UPDATES PER FIT", 15, COLORS[0], True)
    text(36, 84, "How often did a team finish with a clean pass?", 31, INK, True)
    text(
        36,
        119,
        "Eight new layouts × eight orientations per seed. Higher counts are better.",
        19,
        SOFT,
    )
    text(260, 169, "Clean yields by training seed", 17, INK, True)
    text(782, 169, "Total", 17, INK, True, "middle")
    text(975, 169, "Validation", 17, INK, True, "middle")
    text(36, 200, "Training method", 15, SOFT)
    for j in range(6):
        text(294 + 76 * j, 200, j + 16, 16, SOFT, True, "middle")
    text(782, 200, "out of 384", 15, SOFT, False, "middle")
    text(975, 200, "teams out of 600", 15, SOFT, False, "middle")
    for i, (a, label, col) in enumerate(zip(ARMS, NAMES, COLORS, strict=True)):
        y = 215 + 76 * i
        box(26, y, 1048, 68, "white", 8)
        box(26, y, 6, 68, col, 3)
        text(46, y + 40, label, 18, col, True)
        nums = [values[a, "new", j] for j in range(16, 22)]
        for j, v in enumerate(nums):
            x = 294 + 76 * j
            text(x, y + 32, v, 21, INK, True, "middle")
            box(x - 30, y + 45, 60, 7, "#e4eaea", 2)
            if v:
                box(x - 30, y + 45, 60 * v / 64, 7, col, 2)
        count = sum(nums)
        text(782, y + 31, count, 24, col, True, "middle")
        text(782, y + 53, f"{100 * count / 384:.2f}%", 15, SOFT, False, "middle")
        text(
            975,
            y + 41,
            sum(values[a, "validation", j] for j in range(16, 22)),
            23,
            INK,
            True,
            "middle",
        )
    text(
        36,
        475,
        "Each cell counts passes out of 64. A clean pass requires four arrivals and no blocks for the passing pair.",
        16,
        SOFT,
    )
    text(
        36,
        510,
        "The third row is exploratory. Its learned state value is independent of the chosen actions.",
        16,
        SOFT,
    )
    return "\n".join([*svg, "</g></svg>", ""])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tables", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    with args.output.open("x") as stream:
        stream.write(draw(args.tables))
