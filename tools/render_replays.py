"""Rebuild the two GIFs from public viewer data. Optional Pillow 12.3 and DejaVu Sans."""

import base64
import json
import math
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "docs/visuals/replay"
INK, CARD, WHITE = "#0b1929", "#132940", "#f5faff"
MUTED, LINE, SIGNAL = "#b5c9df", "#324960", "#ffd16a"
MINT, ORANGE, BLUE, LILAC = "#54e0bf", "#ff997d", "#87c5ff", "#c5afff"
AGENTS = (MINT, ORANGE, BLUE, LILAC)


def viewer(study):
    text = (ROOT / f"results/{study}.html").read_text(encoding="utf-8")
    return json.JSONDecoder().raw_decode(text.split("const data=", 1)[1])[0]


@lru_cache
def font(size, bold):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(name, size * 2)


class Canvas:
    """Draw at twice the output size to preserve small labels on GitHub."""

    def __init__(self, topic, title, clock):
        self.image = Image.new("RGB", (2240, 1120), INK)
        self.draw = ImageDraw.Draw(self.image)
        self.text(34, 32, topic, 17, MINT)
        self.text(32, 77, title, 34)
        self.box(912, 35, 1088, 88, 12, CARD, LINE)
        self.text(1000, 61, clock, 22, WHITE, "mm")

    def text(self, x, y, text, size, color=WHITE, anchor="lm", bold=True):
        self.draw.text((x * 2, y * 2), text, font=font(size, bold), fill=color, anchor=anchor)

    def box(self, x, y, r, b, radius, fill, outline=None):
        self.draw.rounded_rectangle(
            (2 * x, 2 * y, 2 * r, 2 * b), 2 * radius, fill, outline, width=4
        )

    def line(self, points, color, width=2):
        self.draw.line(
            [(x * 2, y * 2) for x, y in points], fill=color, width=width * 2, joint="curve"
        )

    def dot(self, x, y, r, fill, outline=None):
        self.draw.ellipse(
            ((x - r) * 2, (y - r) * 2, (x + r) * 2, (y + r) * 2), fill, outline, width=4
        )

    def frame(self):
        return self.image.resize((1120, 560), Image.Resampling.LANCZOS)


def write(name, frames, durations):
    DEST.mkdir(exist_ok=True, parents=True)
    # Preserve exact category colors across frames, including rare highlights.
    sample = Image.new("RGB", (1120, 560 * 3))
    for i, k in enumerate((0, 5, -1)):
        sample.paste(frames[k], (0, 560 * i))
    palette = sample.quantize(224, dither=Image.Dither.NONE)
    frames = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    frames[0].save(
        DEST / name,
        save_all=True,
        append_images=frames[1:],
        loop=0,
        duration=durations,
        optimize=True,
        disposal=1,
    )


def decode(record, board):
    raw = base64.b64decode(record[0], validate=True)
    path = [board["start"]] + [list(raw[t : t + 8 : 2]) for t in range(0, len(raw), 8)]
    if any(not set(state) <= set(board["floor"]) for state in path):
        raise ValueError("Path left the board")
    return path


def draw_board(c, left, board, record, path, tick, name, caption):
    t = min(tick, len(path) - 1)
    arrived = [v is not None and v <= t for v in record[1]]
    c.box(left, 123, left + 520, 466, 18, CARD, LINE)
    c.text(left + 24, 157, name, 25)
    c.text(left + 496, 157, f"{sum(arrived)} / 4 arrived", 19, MUTED, "rm")
    c.line([(left + 24, 188), (left + 496, 188)], LINE)

    # The two finished agents retire after their arrival tick. Their goals stay traversable.
    def point(n):
        return left + 68 + 64 * (n % 9), 301 + 64 * (n // 9 - 4)

    for r in range(3, 6):
        for col in range(7):
            n = 9 * r + col
            x, y = point(n)
            if n in board["floor"]:
                bay = n == board["bay"]
                c.box(
                    x - 30,
                    y - 30,
                    x + 30,
                    y + 30,
                    8,
                    "#52432e" if bay else "#243f58",
                    SIGNAL if bay else "#405f79",
                )
            else:
                c.dot(x, y, 2, LINE)
    c.text(left + 210, 237, "Bay  →", 18, SIGNAL, "rm")
    for i, n in enumerate(board["goals"]):
        x, y = point(n)
        color = AGENTS[i]
        c.box(x - 24, y - 24, x + 24, y + 24, 6, INK, color)
        c.text(x, y, "✓" if arrived[i] else "ABCD"[i], 24, color, "mm")
    for i, n in enumerate(path[t]):
        if arrived[i]:
            continue
        x, y = point(n)
        c.dot(x, y, 22, AGENTS[i], INK)
        c.text(x, y, "ABCD"[i], 22, INK, "mm")
    c.text(left + 260, 430, caption, 19, WHITE, "mm")


def paired():
    data = viewer("mixing")
    board = data["maps"][0]
    if (board["suite"], board["family"], board["orientation"]) != ("new", "near_left", "r0"):
        raise ValueError("Unexpected selected map")
    records = [data["catalog"][data["runs"]["16"][arm][0]] for arm in ("qmix", "vdn")]
    paths = [decode(r, board) for r in records]
    if records[0][1:6] != [[8, 5, 1, 1], 1, 3, None, 1] or records[1][1:6] != [
        [None, None, 1, None],
        2,
        None,
        1,
        0,
    ]:
        raise ValueError("Recorded outcomes differ")
    if len(paths[0]) != 9 or len(paths[1]) != 25 or paths[1][9:13] * 4 != paths[1][9:25]:
        raise ValueError("Expected a four-tick loop")
    frames = []
    ticks = [*range(13), 24]
    for t in ticks:
        c = Canvas(
            "POGEMA    /    NEAR LEFT    ·    0°    ·    SEED 16",
            "One corridor, two coordination policies",
            f"Tick {t:02} / 24",
        )
        left = (
            [
                "A and B need to pass.",
                "A enters the bay.",
                "B moves beneath A.",
                "B passes the bay.",
                "A returns to the corridor.",
                "B arrives.",
                "A continues to its goal.",
                "A reaches the bend.",
            ][t]
            if t < 8
            else "Clean yield   ·   Finished at tick 8"
        )
        right = (
            [
                "A and B need to pass.",
                "A and B are blocked.",
                "A enters the bay.",
                "A exits before B passes.",
                "A moves away from its goal.",
                "B approaches the bay.",
                "B enters the bay.",
                "A moves left.",
                "B exits the bay.",
            ][t]
            if t < 9
            else (
                "Timeout   ·   Three goals missed"
                if t == 24
                else "A and B repeat a four-tick loop."
            )
        )
        draw_board(c, 30, board, records[0], paths[0], t, "QMIX", left)
        draw_board(c, 570, board, records[1], paths[1], t, "VDN", right)
        c.dot(48, 511, 12, MINT)
        c.text(70, 511, "Agent", 18, MUTED)
        c.box(178, 499, 202, 523, 4, INK, ORANGE)
        c.text(214, 511, "Goal", 18, MUTED)
        c.text(306, 511, "✓", 24, BLUE, "mm")
        c.text(329, 511, "Arrived", 18, MUTED)
        c.text(1086, 511, "Same start and goals   ·   Ticks 0–12, then 24", 18, WHITE, "rm", False)
        frames.append(c.frame())
    write(
        "paired.gif",
        frames,
        [1400, 1100, 800, 1150, 850, 850, 650, 650, 950, 520, 520, 520, 750, 2200],
    )


def crossing():
    data = viewer("hfo")
    if data["roster"] != [7, 8, 11] or data["seed"] != 37:
        raise ValueError("Expected the three-player scripted crossing")

    # Match hfo.html's field rotation and conversion from normalized coordinates to metres.
    def metric(pair):
        return (37.4 * pair[1], -31.5 * pair[0])

    def screen(p):
        return (530 + p[0] * 17, 120 + p[1] * 17)

    frames = []
    trace = data["views"]["7"][12:21]
    positions = []
    hue = {7: WHITE, 8: MINT, 11: ORANGE}
    for cycle, f in enumerate(trace, 14):
        a, b = f["raw_ids"]
        if f["cycle"] != cycle or a != (11 if cycle <= 18 else 8):
            raise ValueError("Unexpected rank in crossing")
        p = dict(zip(data["roster"], map(metric, [f["self"], *f["players"]]), strict=True))
        positions.append(p)
        c = Canvas(
            "HFO    /    SCRIPTED CROSSING    ·    SEED 37",
            "The nearest teammate changes identity",
            f"Cycle {cycle}",
        )
        c.box(30, 120, 626, 486, 18, "#103b41", "#27565c")
        for x in range(-25, 6, 5):
            c.line([screen((x, 1)), screen((x, 20))], "#1b4b50", 1)
        for y in range(5, 21, 5):
            c.line([screen((-28, y)), screen((5, y))], "#1b4b50", 1)
        c.line([(53, 163), (138, 163)], MUTED)
        for x in (53, 138):
            c.line([(x, 158), (x, 168)], MUTED)
        c.text(96, 142, "5 m", 16, MUTED, "mm")
        for peer in (b, a):
            c.line(
                [screen(p[7]), screen(p[peer])],
                hue[peer] if peer == a else "#72949b",
                4 if peer == a else 2,
            )
        if cycle == 19:
            origin = screen(positions[-2][11])
            end = screen(p[8])
            for i in range(0, 30, 2):
                c.line(
                    [
                        tuple(u + (v - u) * j / 30 for u, v in zip(origin, end, strict=True))
                        for j in (i, i + 1)
                    ],
                    SIGNAL,
                    3,
                )
            c.text(464, 369, "20.61 m", 22, SIGNAL, "mm")
            c.text(464, 398, "Apparent jump", 17, SIGNAL, "mm")
        for u in (7, 8, 11):
            trail = [screen(q[u]) for q in positions]
            if len(trail) > 1:
                c.line(trail, hue[u], 3)
            x, y = trail[-1]
            if u == a:
                c.dot(x, y, 28, None, SIGNAL)
            c.dot(x, y, 21, hue[u], INK)
            c.text(x, y, str(u), 20, INK, "mm")
        c.box(646, 120, 1090, 486, 18, CARD, LINE)
        c.text(675, 157, "Observer #7", 25)
        c.text(1061, 157, "Distance", 18, MUTED, "rm")
        for slot, u in enumerate((a, b)):
            y = 221 + 64 * slot
            c.box(670, y - 26, 1066, y + 26, 8, "#223d54" if slot == 0 else CARD)
            c.text(686, y, f"Slot {slot + 1}", 19, SIGNAL if slot == 0 else MUTED)
            c.text(829, y, f"#{u}", 23, hue[u], "mm")
            c.text(1048, y, f"{math.dist(p[7], p[u]):.2f} m", 21, WHITE, "rm")
        c.line([(672, 328), (1064, 328)], LINE)
        c.text(674, 364, "CYCLES 18 → 19", 17, MUTED)
        c.text(674, 402, "Slot 1     #11 → #8", 26, SIGNAL)
        c.text(674, 448, "Track players by uniform number.", 19, WHITE, "lm", False)
        c.text(34, 524, "Gold ring   ·   Nearest teammate", 18, MUTED)
        c.text(
            1086, 524, "One slot appears to jump 20.61 m in a single cycle.", 19, WHITE, "rm", False
        )
        frames.append(c.frame())
    first = math.dist(positions[4][11], positions[5][8])
    if round(first, 2) != 20.61:
        raise ValueError("Unexpected slot displacement")
    write("crossing.gif", frames, [1050, 500, 500, 500, 1750, 2900, 600, 600, 1100])


if __name__ == "__main__":
    paired()
    crossing()
