"""Render a static comparison from the released paired results."""

import argparse
import json
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]


def render(report):
    ink, muted, teal, red, blue = "#172f35", "#455f64", "#006a55", "#a13a21", "#2959ae"
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1060" height="655" viewBox="0 0 1060 655" role="img" aria-labelledby="title desc">',
        '<title id="title">Shaped QMIX data and bootstrap interventions</title>',
        '<desc id="desc">Holding replay fixed failed to preserve team completion. Paired comparisons show a continuation penalty for arriving larger than the immediate reward.</desc>',
        '<rect width="1060" height="655" rx="14" fill="#f4f6f1"/>',
        '<g font-family="DejaVu Sans, sans-serif">',
    ]

    def text(x, y, s, size=14, color=ink, bold=False, anchor="start"):
        weight = "bold" if bold else "normal"
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{color}" text-anchor="{anchor}">{escape(s)}</text>'
        )

    def line(x1, y1, x2, y2, c, w=1):
        svg.append(f'<path d="M{x1} {y1} L{x2} {y2}" stroke="{c}" stroke-width="{w}"/>')

    text(40, 39, "FLEET MARL    /    CPU ABLATIONS    /    PRE-M2", 14, teal, True)
    text(40, 82, "The learned target favors waiting over finishing", 32, ink, True)
    text(
        40,
        114,
        "All branches start at the same shaped QMIX checkpoints. Only the last row below changes the objective.",
        16,
        muted,
    )
    svg.append('<rect x="26" y="138" width="1008" height="390" rx="12" fill="white"/>')
    text(45, 174, "Team completions over training", 20, ink, True)
    text(45, 200, "Per 300 evaluations  ·  seeds 10–12", 14, muted)
    x = lambda s: 88 + (s - 512) * 442 / 688
    y = lambda n: 417 - 192 * n / 100
    for n in (0, 25, 50, 75, 100):
        line(88, y(n), 530, y(n), "#d7e2df")
        text(76, y(n) + 5, str(n), 13, muted, anchor="end")
    for step in (512, 600, 720, 960, 1200):
        text(x(step), 438, str(step), 13, muted, anchor="middle")
    for name, colour, label, offset in [
        ("control", red, "Original", 0),
        ("static", blue, "Frozen replay", 125),
        ("fixed_target", teal, "Frozen target¹", 298),
    ]:
        row = report["scores"]["causes/" + name]
        points = sorted((int(k[4:]), v["teams"]) for k, v in row.items() if k.startswith("val-"))
        coords = " ".join(f"{x(s)},{y(n)}" for s, n in points)
        dash = ' stroke-dasharray="4 5"' if name == "static" else ""
        svg.append(
            f'<polyline points="{coords}" stroke="{colour}" stroke-width="3" fill="none"{dash}/>'
        )
        for s, n in points:
            svg.append(f'<circle cx="{x(s)}" cy="{y(n)}" r="3.4" fill="{colour}"/>')
        line(59 + offset, 460, 80 + offset, 460, colour, 3)
        text(87 + offset, 465, label, 13, colour, True)
    text(51, 497, "¹ Same control experience. All 34 final wins came from one seed.", 13, muted)
    line(559, 164, 559, 498, "#d7e2df")
    text(582, 174, "Finish minus wait at 1,200 updates", 20, ink, True)
    text(582, 200, "Mean over 256 matched starts × six fits", 14, muted)
    detail = report["paired"]["1200"]
    for i, (name, key) in enumerate(
        [
            ("Immediate", "reward_gap"),
            ("Future value", "bootstrap_gap"),
            ("Total target", "target_gap"),
        ]
    ):
        v = detail[key]
        pos = 254 + i * 62
        col = teal if v > 0 else red
        text(582, pos + 6, name, 14, ink, True)
        line(849, pos, 849 + 205 * v, pos, col, 23)
        text(1008, pos + 6, f"{v:+.3f}", 15, col, True, "end")
    line(849, 223, 849, 406, "#90a6a3", 1.6)
    text(
        583,
        442,
        f"Waiting had the higher target in {detail['target_prefers_wait']:,} / {detail['n']:,} pairs.",
        15,
        ink,
        True,
    )
    text(583, 469, "The other three agents waited in both cases.", 14, muted)
    text(583, 493, "These are model predictions on the training map.", 14, muted)
    text(40, 568, "Same recorded inputs, reduced bootstrap", 18, ink, True)
    scores = report["scores"]
    text(
        40,
        597,
        "Team completions at 1,200 updates from 300 validation evaluations, with the same progress rewards.",
        15,
        muted,
    )
    for x0, key, name in [
        (40, "causes/control", "Full bootstrap"),
        (365, "tape/half", "Half bootstrap"),
        (696, "tape/zero", "No bootstrap"),
    ]:
        n = scores[key]["val-1200"]["teams"]
        text(x0, 633, f"{name}     {n} / 300", 18, teal if n else red, True)
    svg.append("</g></svg>")
    return "\n".join(svg) + "\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    report = json.loads((ROOT / "results/ablation.json").read_text())
    with p.parse_args().out.open("x", encoding="utf8") as file:
        file.write(render(report))
