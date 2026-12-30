"""Draw the original pocket outcomes for three training schedules, entirely offline."""

import argparse
import csv
from pathlib import Path
from xml.sax.saxutils import escape

SEEDS = range(16, 22)
ARMS = {
    "plain": "Plain GRU",
    "attention": "Attention",
    "radio": "Radio",
    "both": "Attention + radio",
}
PANELS = {
    "shelves": (2400, "Shelf training", "2,400 updates"),
    "longer": (2912, "More shelves", "2,912 updates · shelf only"),
    "practice": (2912, "Bay practice", "2,912 updates · mixed practice"),
}
METRICS = (
    ("team", "Team", "#2e5c90"),
    ("early_team", "Early", "#006954"),
    ("clean", "Clean", "#9e3c19"),
)


def totals(rows):
    """Keep one final, as-trained result per arm, schedule and seed."""
    selected = {}
    for r in rows:
        group, arm = r["group"], r["arm"]
        if group not in PANELS or arm not in ARMS or r["mode"] != "on" or r["family"] != "pocket":
            continue
        if int(r["step"]) != PANELS[group][0]:
            continue
        seed = int(r["seed"])
        key = group, arm, seed
        if seed not in SEEDS or key in selected or int(r["n"]) != 8:
            raise ValueError(f"unexpected or repeated pocket sample {key}")
        counts = tuple(int(r[m]) for m, _, _ in METRICS)
        team, early_team, clean = counts
        if not 0 <= clean <= early_team <= team <= 8:
            raise ValueError(f"inconsistent pocket counts {key}")
        selected[key] = counts
    data = {}
    for group in PANELS:
        for arm in ARMS:
            missing = [s for s in SEEDS if (group, arm, s) not in selected]
            if missing:
                raise ValueError(f"missing pocket seeds for {group} {arm}: {missing}")
            values = (selected[group, arm, s] for s in SEEDS)
            data[group, arm] = tuple(map(sum, zip(*values, strict=True)))
    return data


def render(source):
    with source.open(encoding="utf-8", newline="") as f:
        data = totals(csv.DictReader(f))
    ink, muted, grid, teal = "#173539", "#476466", "#e3ebe9", "#006954"
    title = "Passing-bay outcomes by training schedule"
    notes = [
        "All four robots reach their goals within 24 ticks.",
        "The team finishes and a passing robot enters the bay before either passing robot is blocked.",
        "The team finishes with zero blocked moves by the passing pair. Waiting is allowed.",
    ]
    scope = "Each policy faces the same eight orientations of one pocket across six fits, for 48 cases per schedule."
    branch = "Both continuations start at update 2,400. Bay practice replaces 256 of the next 512 shelf episodes with similar corridors."
    desc = [scope, branch]
    desc.extend(f"{m}. {note}" for (_, m, _), note in zip(METRICS, notes, strict=True))
    desc.append("Counts in order of team, early and clean.")
    for group, (_, heading, sub) in PANELS.items():
        desc.append(f"{heading}, {sub}.")
        for arm, label in ARMS.items():
            desc.append(f"{label}, {', '.join(map(str, data[group, arm]))}.")
    svg = [
        (
            '<svg xmlns="http://www.w3.org/2000/svg" width="1176" height="698" '
            'viewBox="0 0 1176 698" role="img" aria-labelledby="title desc">'
        ),
        f'<title id="title">{title}</title>',
        f'<desc id="desc">{escape(" ".join(desc))}</desc>',
        '<rect width="1176" height="698" rx="14" fill="#f2f6f2"/>',
        '<g font-family="DejaVu Sans, sans-serif">',
    ]

    def text(x, y, value, size=15, color=ink, bold=False, anchor="start"):
        w = "bold" if bold else "normal"
        svg.append(
            f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{w}" '
            f'text-anchor="{anchor}">{escape(str(value))}</text>'
        )

    def rect(x, y, width, height, fill, radius=0):
        svg.append(
            f'<rect x="{x}" y="{y}" width="{width}" height="{height}" rx="{radius}" fill="{fill}"/>'
        )

    text(34, 35, "FLEET MARL     /     LOCAL QMIX     /     SEEDS 16–21", 14, teal, True)
    text(32, 78, title, 30, ink, True)
    text(34, 110, scope, 17, muted)
    rect(22, 134, 1132, 414, "white", 12)
    text(42, 168, "Policy", 19, ink, True)
    text(42, 192, "As trained", 14, muted)
    for i, label in enumerate(ARMS.values()):
        y = 250 + 77 * i
        if i:
            rect(38, y - 18, 1100, 1, grid)
        for j, line in enumerate(label.split(" + ")):
            text(
                42,
                y + (18 if " + " in label else 26) + 19 * j,
                ("+ " if j else "") + line,
                15,
                ink,
                True,
            )
        for j, (_, metric, color) in enumerate(METRICS):
            text(222, y + 5 + j * 21, metric, 14, color, True, "end")
    for i, (group, (_, heading, sub)) in enumerate(PANELS.items()):
        x = 246 + 304 * i
        if i:
            rect(x - 15, 150, 1, 382, grid)
        text(x, 168, heading, 19, ink, True)
        text(x, 192, sub, 14, muted)
        for tick in range(0, 49, 12):
            text(x + 5 * tick, 222, tick, 13, muted, anchor="middle")
            rect(x + 5 * tick, 231, 1, 302, grid)
        for row, arm in enumerate(ARMS):
            for j, count in enumerate(data[group, arm]):
                color = METRICS[j][2]
                y = 250 + 77 * row + 21 * j
                rect(x, y - 5, 240, 10, grid)
                # Every case spans exactly five pixels. Zero leaves an empty track.
                if count:
                    rect(x, y - 5, count * 5, 10, color)
                text(x + 276, y + 5, count, 15, color, True, "end")
    for i, ((_, label, color), note) in enumerate(zip(METRICS, notes, strict=True)):
        text(34, 580 + 26 * i, label, 15, color, True)
        text(104, 580 + 26 * i, note)
    text(34, 671, branch, 15, muted)
    return "\n".join(svg + ["</g></svg>", ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_csv", type=Path)
    parser.add_argument("output_svg", type=Path)
    args = parser.parse_args()
    chart = render(args.results_csv)
    with args.output_svg.open("x", encoding="utf-8", newline="\n") as f:
        f.write(chart)
