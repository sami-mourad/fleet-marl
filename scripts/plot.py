"""Make the README's paired-throughput chart directly from the audit receipt."""

import argparse
import json
from pathlib import Path


def render(data):
    items = []

    def x(value):
        return 232 + (value - 0.5) * 345

    def label(px, py, text, size=16, anchor="start", color="#14314a", weight=500):
        items.append(
            f'<text x="{px}" y="{py}" fill="{color}" font-size="{size}" '
            f'text-anchor="{anchor}" font-weight="{weight}">{text}</text>'
        )

    items.append('<rect width="960" height="438" rx="16" fill="#f4f8fa"/>')
    label(30, 42, "Throughput with application-owned slots", 25, weight=700)
    label(
        30,
        70,
        "Rate relative to the native return path  ·  Each dot is one paired seed",
        17,
        color="#425d72",
    )
    for tick in (0.5, 1, 1.5, 2):
        color = "#284559" if tick == 1 else "#c6d5df"
        items.append(f'<path d="M{x(tick)} 119V395" stroke="{color}" stroke-dasharray="5 4"/>')
        label(x(tick), 110, f"{tick:g}×", 16, "middle", "#284559")
    label(922, 110, "Median", 16, "end")
    for i, (pair, group, color) in enumerate(
        (("RS/R", "Ray", "#006e61"), ("PS/P", "Python pipe", "#285a99"))
    ):
        top = 133 + i * 146
        label(30, top, group, 18, color=color, weight=700)
        for j, (work, title) in enumerate(
            (("noop", "Replay only"), ("learner", "Replay + QMIX"), ("live", "Live + QMIX"))
        ):
            y = top + 26 + 37 * j
            label(30, y + 5, title)
            row = data["live" if work == "live" else "replay"]["paired"][work][pair]
            ratios = row["ratios"]
            items.append(
                f'<line x1="{x(min(ratios))}" x2="{x(max(ratios))}" y1="{y}" y2="{y}" stroke="{color}" opacity=".48" stroke-width="2"/>'
            )
            for idx, n in enumerate(ratios):
                items.append(
                    f'<circle cx="{x(n):.2f}" cy="{y + 4 * (idx - 2)}" r="5.2" fill="{color}" stroke="#fff"><title>Seed {row["seeds"][idx]} · {n:.3f}×</title></circle>'
                )
            label(922, y + 6, f"{row['median']:.2f}×", 18, "end", color, 700)
    label(
        30,
        419,
        "1× indicates equal throughput. Higher values favor shared slots. Linux CPU, one producer.",
        16,
        color="#425d72",
    )
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" width="960" height="438" viewBox="0 0 960 438" '
        'font-family="Arial, sans-serif" role="img" aria-labelledby="title desc">'
        '<title id="title">Paired throughput ratios by runtime</title>'
        '<desc id="desc">Only the Ray replay-only comparison favors shared slots on every seed.</desc>'
        + "\n".join(items)
        + "</svg>\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("receipt", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    with args.output.open("x", encoding="utf8") as out:
        out.write(render(json.loads(args.receipt.read_text(encoding="utf8"))))
