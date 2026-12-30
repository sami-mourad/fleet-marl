"""Draw the passing-bay comparison of wall handling rules from per-seed counts."""

import argparse
import csv
from pathlib import Path
from xml.sax.saxutils import escape

SEEDS = range(16, 22)
FITS = (("raw", "raw"), ("wait", "wait"), ("mask", "mask"), ("bridge", "mask"))
CONTROLS = (("raw", "wait"), ("raw", "mask"))
PANELS = {"pocket": ("Original pocket", 8), "fresh": ("Fresh layouts", 64)}
METRICS = (
    ("team", "Team", "#325d91", "All four robots finish."),
    (
        "yield_clean",
        "Clean yield",
        "#006954",
        "All four finish. The pair reverses order while one shelters in the bay. Neither passing robot is blocked.",
    ),
    (
        "unaided",
        "Unaided",
        "#9c4017",
        "A clean yield in which neither member of the pair proposes a move into a static wall.",
    ),
)


def totals(rows):
    """Select the six planned cells and require a complete paired panel."""
    samples = {}
    for row in rows:
        group = row["group"]
        cell = row["train"], row["execute"]
        if group not in PANELS or cell not in FITS + CONTROLS:
            continue
        seed = int(row["seed"])
        key = group, cell, seed
        if seed not in SEEDS or key in samples or int(row["n"]) != PANELS[group][1]:
            raise ValueError(f"unexpected or duplicate sample {key}")
        counts = tuple(int(row[name]) for name, *_ in METRICS)
        team, clean, unaided = counts
        if not 0 <= unaided <= clean <= team <= int(row["n"]):
            raise ValueError(f"inconsistent counts {key}")
        samples[key] = counts
    summary = {}
    for group in PANELS:
        for cell in FITS + CONTROLS:
            missing = [s for s in SEEDS if (group, cell, s) not in samples]
            if missing:
                raise ValueError(f"missing {group} seeds for {cell} {missing}")
            per_seed = (samples[group, cell, s] for s in SEEDS)
            summary[group, cell] = tuple(map(sum, zip(*per_seed, strict=True)))
    return summary


def render(source):
    with source.open(encoding="utf-8", newline="") as f:
        counts = totals(csv.DictReader(f))
    ink, muted, grid = "#173539", "#476466", "#e3ebe9"
    title = "Passing-bay outcomes under different wall rules"
    scope = "Each layout repeats in eight orientations across six seeds. Bars show shares of all cases. Labels give counts."
    sections = (
        ("Trained from scratch", FITS, 211),
        ("Execution-only controls with the original raw weights", CONTROLS, 519),
    )
    rules = (
        "Raw keeps all five actions. Wait replaces moves into walls with waits. Mask excludes wall moves before selection.",
        "Bridge uses Mask for greedy actions. For exploration it draws from all five actions and applies the Wait rule.",
    )
    desc = [scope, *rules, *(f"{label}. {note}" for _, label, _, note in METRICS)]
    for group, (label, size) in PANELS.items():
        desc.append(
            f"{label}, {size * len(SEEDS)} cases. Counts in order of team, clean yield and unaided."
        )
        for section, cells, _ in sections:
            desc.append(section + ".")
            for train, execute in cells:
                values = ", ".join(map(str, counts[group, (train, execute)]))
                desc.append(f"Train {train}, execute {execute}, {values}.")
    svg = [
        (
            '<svg xmlns="http://www.w3.org/2000/svg" width="1184" height="865" '
            'viewBox="0 0 1184 865" role="img" aria-labelledby="title desc">'
        ),
        f'<title id="title">{escape(title)}</title>',
        f'<desc id="desc">{escape(" ".join(desc))}</desc>',
        '<g font-family="DejaVu Sans, sans-serif">',
    ]

    def text(x, y, value, size=15, color=ink, bold=False, anchor="start"):
        weight = "bold" if bold else "normal"
        svg.append(
            f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{weight}" '
            f'text-anchor="{anchor}">{escape(str(value))}</text>'
        )

    def rect(x, y, width, height, fill, radius=0):
        svg.append(
            f'<rect x="{x}" y="{y}" width="{width}" height="{height}" rx="{radius}" fill="{fill}"/>'
        )

    rect(0, 0, 1184, 865, "#f2f6f2", 14)
    text(34, 33, "FLEET MARL     /     LOCAL QMIX     /     SEEDS 16–21", 14, "#006954", True)
    text(32, 74, title, 30, ink, True)
    text(34, 105, scope, 17, muted)
    rect(22, 126, 1140, 574, "white", 12)
    text(42, 164, "Train", 16, ink, True)
    text(127, 164, "Execute", 16, ink, True)
    text(42, 190, "Wall handling rule", 14, muted)
    for i, (group, (heading, size)) in enumerate(PANELS.items()):
        x = 332 + 416 * i
        text(x, 163, heading, 20, ink, True)
        text(x + 386, 163, f"{len(SEEDS) * size} cases", 16, muted, True, "end")
        for tick in (0, 25, 50, 75, 100):
            col = x + 336 * tick // 100
            text(col, 194, f"{tick}%", 13, muted, anchor="middle")
            rect(col, 244, 1, 439, grid)
    rect(733, 144, 1, 540, grid)
    for section, cells, start in sections:
        rect(34, start, 1116, 30, "#e8f2ee", 4)
        text(43, start + 20, section, 14, ink, True)
        for row, cell in enumerate(cells):
            y = start + 48 + row * 69
            if row:
                rect(42, y - 16, 1100, 1, grid)
            text(42, y + 24, cell[0].title(), 15, ink, True)
            text(127, y + 24, cell[1].title(), 15, ink, True)
            for j, (_, label, color, _) in enumerate(METRICS):
                center = y + 19 * j
                text(305, center + 5, label, 14, color, True, "end")
                for i, (group, (_, size)) in enumerate(PANELS.items()):
                    count = counts[group, cell][j]
                    x = 332 + 416 * i
                    height = 12 if j == 1 else 8
                    top = center - height // 2
                    rect(x, top, 336, height, grid)
                    # No minimum bar width. Even a single fresh case spans 0.875 units.
                    if count:
                        rect(x, top, 336 * count / (len(SEEDS) * size), height, color)
                    text(x + 386, center + 5, count, 15, color, True, "end")
    for i, (_, label, color, note) in enumerate(METRICS):
        text(34, 729 + 24 * i, label, 15, color, True)
        text(150, 729 + 24 * i, note)
    for i, line in enumerate(rules):
        text(34, 813 + 24 * i, line, 15, muted)
    return "\n".join(svg + ["</g></svg>", ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_csv", type=Path)
    parser.add_argument("output_svg", type=Path)
    args = parser.parse_args()
    chart = render(args.results_csv)
    with args.output_svg.open("x", encoding="utf-8", newline="\n") as output:
        output.write(chart)
