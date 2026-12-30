"""Render verified pilot results as a self-contained, script-free HTML report."""

import argparse
import csv
import json
import math
import sys
from html import escape
from itertools import groupby
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fleetbench import records

RUNS = ("cpu", "team", "solo", "resumed", "replay", "live", "tune", "limited")
ARMS = ("L", "P", "PS", "R", "RS")
POLICIES = {"fixed": "#155a91", "rule": "#007665", "tuned": "#773e9e"}
WORK = {"noop": "Replay only", "learner": "Replay + QMIX", "live": "Fresh rollouts + QMIX"}

CSS = """
*{box-sizing:border-box}html{color:#102d3f;background:#eff4f5;font:16px/1.54 system-ui,sans-serif}
body{margin:0}main,header,footer{max-width:1120px;margin:auto;padding:24px}
header{padding-block:45px 35px}header p{max-width:800px;color:#d9e7f0;font-size:1.12rem}
.hero{background:#0e2b3f;border-top:6px solid #5fd7bb;color:white}
.tag{font:700 .8rem ui-monospace,monospace;letter-spacing:.12em;text-transform:uppercase;color:#00705f}
header .tag{color:#82e7cc}h1,h2,h3,p,figure{margin:0}h1,h2{letter-spacing:-.035em;line-height:1.15}
h1{font-size:clamp(2rem,4.7vw,3.6rem);margin:18px 0}h2{font-size:1.8rem;margin:10px 0}
h3{font-size:1.03rem}nav{display:flex;gap:8px 26px;flex-wrap:wrap;margin-top:23px}
a{color:#a2f2dc;font-weight:650;text-underline-offset:4px}a:focus-visible,summary:focus-visible{outline:3px solid #d08026}
main{display:grid;gap:20px}section{background:white;padding:28px;border:1px solid #d3e0e4;border-radius:14px;min-width:0}
p{max-width:92ch;color:#3d5666}p+p,details{margin-top:14px}
.scroll{overflow-x:auto;margin:16px 0}table{font-variant-numeric:tabular-nums;border-collapse:collapse;font-size:.9rem;
width:100%;text-align:right;white-space:nowrap}caption{text-align:left;font-weight:700;font-size:.98rem;padding-bottom:9px}
th,td{padding:10px 12px;border-bottom:1px solid #dfe8ec}thead th{color:#325364;background:#eff5f6;font-size:.85rem}
th:first-child{text-align:left}tbody tr:hover{background:#effaf7}
.note{padding:12px 16px;color:#17473f;background:#ebf8f3;border-left:4px solid #168775}
details{border-top:1px solid #d6e2e6;padding-top:14px}summary{cursor:pointer;font-weight:650;color:#075f60}
.charts{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px;margin-top:18px}
figure{background:#f6f9fb;padding:14px 10px;border:1px solid #dce7ec;border-radius:9px}
figcaption{text-align:center;font-weight:700}svg{width:100%;height:auto;display:block}
svg text{font:13px system-ui,sans-serif;fill:#354c60}
footer{color:#375565;padding-top:0;font-size:.85rem;overflow-wrap:anywhere}code{font-size:.92em}
@media(max-width:820px){.charts{grid-template-columns:1fr}section{padding:18px}main{padding:14px}
th,td{padding:8px}header{padding:28px 18px}h2{font-size:1.5rem}figure{padding:10px 0}
tbody th{position:sticky;left:0;background:white}}
@media print{html{background:white;font-size:10pt}main{display:block}nav{display:none}header,main,footer,section{padding:8px}
.hero,header p,header .tag{background:white;color:#102d3f}section{border:none}h2,summary{break-after:avoid}
table,figure,.note{break-inside:avoid}.scroll{overflow:visible}th,td{padding:5px}table,thead th{font-size:8pt}
.charts{grid-template-columns:1fr 1fr}tbody th{position:static}}
"""


def table(caption, columns, rows):
    head = "".join(f'<th scope="col">{escape(c)}</th>' for c in columns)
    body = ""
    for label, *values in rows:
        cells = "".join(f"<td>{escape(str(v))}</td>" for v in values)
        body += f'<tr><th scope="row">{escape(str(label))}</th>{cells}</tr>'
    return (
        f'<div class="scroll" tabindex="0" role="region" aria-label="{escape(caption)}">'
        f"<table><caption>{escape(caption)}</caption><thead><tr>{head}</tr></thead>"
        f"<tbody>{body}</tbody></table></div>"
    )


def controls(plans):
    count = 0
    for block in plans:
        for arm in ARMS:
            probe = block["controls"][arm]
            base, changed = probe["clean"], probe["perturbed"]
            if (
                base["initial"] != changed["initial"]
                or any(base[k] == changed[k] for k in ("loss", "actor", "input_sha256"))
                or any(r["grad_norm"] <= 0 or r["initial"] == r["actor"] for r in (base, changed))
            ):
                raise ValueError(f"Failed action control at seed {block['seed']} on {arm}")
            count += 1
    return count


def transport(replay, live, probes):
    rates, paired, clocks = [], [], []
    for consumer, label in WORK.items():
        summary = live if consumer == "live" else replay
        runs = [r for r in summary["runs"] if r["consumer"] == consumer]
        by_arm = {a: [r for r in runs if r["arm"] == a] for a in ARMS}
        rates.append(
            [
                label,
                runs[0]["unit"],
                *[f"{median(r['rate'] for r in by_arm[a]):,.1f}" for a in ARMS],
            ]
        )
        for pair in ("PS/P", "RS/R"):
            stats = summary["paired"][consumer][pair]
            interval = stats["bootstrap95"]
            ratios = " · ".join(f"{v:.3f}" for v in stats["ratios"])
            paired.append(
                [
                    label,
                    pair,
                    f"{stats['median']:.3f}×",
                    f"{interval[0]:.3f} – {interval[1]:.3f}" if interval else "Unavailable",
                    ratios,
                ]
            )
        for arm, rows in by_arm.items():
            values = [median(r["cold_ms"] for r in rows), median(r["warmup_ms"] for r in rows)]
            values += [
                median(r["timings"][key][q] for r in rows)
                for key, q in (
                    ("fetch_ms", "p50"),
                    ("update_ms", "p50"),
                    ("total_ms", "p50"),
                    ("total_ms", "p95"),
                )
            ]
            clocks.append([label, arm, *(f"{v:,.2f}" for v in values)])

    def scope(summary, consumer):
        pair = summary["paired"][consumer]["PS/P"]
        seeds = ", ".join(map(str, pair["seeds"]))
        return (
            f"{len(pair['seeds'])} seeds ({seeds}), {summary['warmup_rounds']} warm-up "
            f"and {summary['runs'][0]['timed_rounds']} timed rounds per run"
        )

    return f"""
    <section id="transport"><div class="tag">01 / Transport</div>
    <h2>What changes when workers write shared slots?</h2>
    <p>L runs in process. P sends data through a Python pipe and R uses native Ray returns.
    PS and RS give the same workers application-owned slots in <code>/dev/shm</code>.
    Ray can already use shared memory. Each ratio compares paths within one runtime.</p>
    {table("Median rate across seeds", ["Workload", "Unit", *ARMS], rates)}
    {
        table(
            "Shared ÷ native rate · above 1 favors shared slots",
            ["Workload", "Pair", "Median", "95% interval", "Ratios in seed order"],
            paired,
        )
    }
    <p>Replay used {scope(replay, "learner")}. Live collection used {scope(live, "live")}.
    The ratio is the median of within-seed ratios. The exploratory intervals resample those pairs
    10,000 times. Short runs and few seeds limit precision.</p>
    <p class="note">{len(replay["runs"]) + len(live["runs"])} runs passed the matched-work checks.
    Flipping a consumed action changed the loss and updated actor in all {probes} control pairs.</p>
    <details><summary>Inspect cold starts, warm-up and timed rounds</summary>
    {
        table(
            "Median across seeds · milliseconds",
            [
                "Workload",
                "Arm",
                "Pool start",
                "Warm-up",
                "Fetch p50",
                "Update p50",
                "Round p50",
                "Round p95",
            ],
            clocks,
        )
    }
    <p>Pool startup is shared by both replay consumers. Warm-up totals precede timed rounds.
    Ray initialization ran once per study outside pool startup
    ({replay["ray"]["init_ms"] / 1000:.2f} s replay, {live["ray"]["init_ms"] / 1000:.2f} s live).
    Live fetch includes policy publication and environment steps. Round totals include verification.</p>
    </details></section>"""


def read_trace(folder, summary):
    series = {p: [] for p in POLICIES}
    digests = {}
    with (folder / "events.jsonl").open(encoding="utf8") as stream:
        for row in map(json.loads, stream):
            if row["phase"] != "E07" or row["policy"] not in series:
                continue
            values, i = series[row["policy"]], row["window"]
            if len(values) != i or row["digest"] != digests.setdefault(i, row["digest"]):
                raise ValueError("Controller plans disagree")
            values.append((row["measurement"]["age_ms"]["p95"], row["config"]))
    for p, values in series.items():
        if (
            len(values) != len(summary["held_out_delays_ms"])
            or max(v for v, _ in values) != summary["policies"][p]["worst_window_p95_ms"]
        ):
            raise ValueError("Controller summary disagrees with window data")
    return series


def chart(label, series, data, maximum):
    """Use redundant marker shapes plus an exact HTML table for each graph."""
    loads, limit = data["held_out_delays_ms"], data["age_ms"]
    bottom, top = 205, 39
    width = 390 / len(loads)

    def y(ms):
        return bottom - (bottom - top) * ms / maximum

    svg = [
        (
            f'<svg viewBox="0 0 455 259" role="img" aria-label="{escape(label)}. '
            'Window p95 age in milliseconds. Exact data in the window table.">'
        )
    ]
    left = 45
    for (sender, hold), group in groupby(loads):
        size = len(list(group)) * width
        svg.append(
            f'<path d="M{left} {top}V{bottom}" stroke="#cad9df" stroke-dasharray="3 4"/>'
            f'<text text-anchor="middle" x="{left + size / 2}" y="224">{sender:g} / {hold:g}</text>'
        )
        left += size
    for value in (0, maximum, limit):
        color = "#aa4314" if value == limit else "#c7d6de"
        svg.append(
            f'<path d="M45 {y(value)}H435" stroke="{color}" stroke-dasharray="5 3"/>'
            f'<text x="37" y="{y(value) + 4}" text-anchor="end">{value:g}</text>'
        )
    for i, (policy, color) in enumerate(POLICIES.items()):
        points = [
            (45 + (j + 0.5) * width + (i - 1) * 3, y(age))
            for j, (age, _) in enumerate(series[policy])
        ]
        line = " ".join(f"{u:.1f},{v:.1f}" for u, v in points)
        svg.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.2" points="{line}"/>')
        legend_x = 91 + i * 109
        svg.append(f'<text x="{legend_x + 10}" y="20">{policy.title()}</text>')
        shape = (
            '<circle r="4.2"/>',
            '<path d="M0 -6L5 0L0 6L-5 0Z"/>',
            '<rect x="-4" y="-4" width="8" height="8"/>',
        )[i]
        for u, v in [*points, (legend_x, 16)]:
            svg.append(
                f'<g transform="translate({u:.1f} {v:.1f})" fill="{color}" stroke="white">{shape}</g>'
            )
    svg.append(
        '<text text-anchor="middle" x="240" y="248">Sender / eligibility delay (ms)</text></svg>'
    )
    return f"<figure><figcaption>{escape(label)}</figcaption>{''.join(svg)}</figure>"


def tuning(base, studies):
    rows, charts, windows = [], [], []
    maximum = 10 * math.ceil(
        1.12
        * max(
            max(s["age_ms"], *(r["worst_window_p95_ms"] for r in s["policies"].values()))
            for s in studies.values()
        )
        / 10
    )
    for key, data in studies.items():
        bw = data["synthetic_bandwidth_mbps_per_worker"]
        label = f"{bw:g} Mbit/s synthetic" if bw else "No added bandwidth limit"
        series = read_trace(base / key, data)
        charts.append(chart(label, series, data, maximum))
        for policy in POLICIES:
            r = data["policies"][policy]
            status = "Within" if r["meets_age_budget"] else "Exceeded"
            rows.append(
                [
                    label,
                    policy.title(),
                    f"{r['episodes_per_s_without_calibration']:,.1f}",
                    f"{r['calibration_ms'] / 1000:.3f}",
                    f"{r['episodes_per_s']:,.1f}",
                    f"{r['worst_window_p95_ms']:.1f}",
                    status,
                ]
            )
        values = [
            [i + 1, f"{u:g} / {d:g}", *[f"{a:.2f} · {k}/{q}" for a, (k, q) in trial]]
            for i, ((u, d), trial) in enumerate(
                zip(data["held_out_delays_ms"], zip(*series.values()))
            )
        ]
        windows.append(
            table(
                label + " · p95 ms and K/Q",
                ["Window", "Delays (ms)", "Fixed", "Rule", "Tuned"],
                values,
            )
        )
    tune = studies["tune"]
    return f"""
    <section id="adapt"><div class="tag">02 / Adaptive delivery</div>
    <h2>Can a faster queue meet the latency budget?</h2>
    <p>Each policy receives the same frozen replay in each window. A hand-written rule and
    a calibrated search adjust episodes per delivery (K) and credits per worker (Q) after a
    window. A policy must match the fixed rate after calibration and keep every window within budget.</p>
    <div class="charts">{"".join(charts)}</div>
    <p>Each marker shows one window’s p95 age from submission through verified copy, in milliseconds.
    The orange line marks the {tune["age_ms"]:g} ms budget. The sender sleeps before publication.
    The driver can hold received work before acceptance. Extra bandwidth cost is simulated by a
    payload-dependent sleep per worker.</p>
    {
        table(
            "Checked episodes per second · calibration charged once",
            [
                "Load",
                "Policy",
                "Before cost",
                "Cost (s)",
                "After cost",
                "Worst p95 (ms)",
                "Age budget",
            ],
            rows,
        )
    }
    <p>One changing load trace per condition on {escape(tune["arm"])}. The retrospective fastest
    fixed settings meeting the age budget were {escape(tune["best_offline_fixed"] or "none")}
    without the bandwidth limit and {escape(studies["limited"]["best_offline_fixed"] or "none")}
    with it. No future loads entered the controller.</p>
    <details><summary>Inspect every window and delivery setting</summary>{
        "".join(windows)
    }</details>
    </section>"""


def learning(base):
    rows = []
    for name, label, agents in (("solo", "Open board · solo", 1), ("team", "Shelves · team", 4)):
        result = records.read(base / name / "training.json")
        with (base / name / "evaluations.csv").open(encoding="utf8") as f:
            trials = list(csv.DictReader(f))
        for split in ("val", "test"):
            for policy in ("greedy", "random"):
                data = [
                    r
                    for r in trials
                    if r["split"] == split
                    and r["policy"] == policy
                    and (policy == "random" or int(r["step"]) == result["steps"])
                ]
                if not data:
                    raise ValueError("Expected a frozen test and validation result")
                completed = sum(int(r["csr"]) for r in data)
                arrivals = sum(int(r["arrivals"]) for r in data)
                rows.append(
                    [
                        label,
                        split,
                        policy,
                        f"{result['ticks']:,}",
                        f"{completed}/{len(data)}",
                        f"{arrivals}/{len(data) * agents}",
                    ]
                )
    validation = []
    for name in ("solo", "shelf-solo", "open-four", "team"):
        for seed in (7, 8, 9):
            path = base / "validation" / f"{name}-{seed}"
            if not records.verify(path)["source_matches"]:
                raise ValueError("Validation source changed")
            trial = records.read(path / "training.json")
            if (
                trial["heldout"] is not None
                or trial["tick_budget"] != 12000
                or not 12000 <= trial["ticks"] < 12024
                or trial["plan"]["seed"] != seed
            ):
                raise ValueError("Invalid validation budget or split")
            val = trial["validation"]
            denominator = trial["plan"]["task"]["agents"] * 20
            counts = []
            for policy in ("greedy", "random"):
                counts.extend(
                    [
                        f"{round(20 * val[policy]['csr'])}/20",
                        f"{round(denominator * val[policy]['isr'])}/{denominator}",
                    ]
                )
            validation.append([name, seed, trial["ticks"], trial["steps"], *counts])
    resume = records.compare_resume(base / "team", base / "resumed")
    return f"""
    <section id="quality"><div class="tag">03 / Learning and recovery</div>
    <h2>Who actually reached the goal?</h2>
    <p>The greedy actor sees local observations and its previous action. Only the training mixer
    sees the full team state. Each validation or test row uses the same scenarios as the matched
    random policy. The solo board changes starts and goals. The team test also moves the cross aisle.</p>
    {
        table(
            "Online training · one fit per task",
            ["Task", "Split", "Policy", "Training ticks", "All arrived", "Individuals"],
            rows,
        )
    }
    <p>The short pilot used one training seed per task. A paired scenario difference
    alone cannot tell us how stable training is. These short runs test the implementation and
    expose failure cases.</p>
    <h3 style="margin-top:22px">Follow-up at 12,000 unique ticks</h3>
    <p>Three training seeds per task, scored on validation scenarios only. The actor is frozen
    at the first complete episode reaching the budget. Seed 7 extends the short pilot for solo and team. The shelf-solo and open-four rows are exploratory controls.
    Each fit faces the same 20 scenarios and random reference. The test set stayed closed.</p>
    {
        table(
            "Final validation · greedy compared with random",
            [
                "Task",
                "Seed",
                "Ticks",
                "Updates",
                "All arrived",
                "Individuals",
                "Random all",
                "Random individuals",
            ],
            validation,
        )
    }
    <p class="note">The CPU run restarted at update {resume["resumed_at"]}. All
    {resume["matched_updates"]} subsequent update records matched, including ordered sample IDs,
    input hashes and losses. The final learner and replay state matched too.</p></section>"""


def profile(data):
    rows = []
    for c in data["candidates"]:
        warm = c["warm_ms"]
        rows.append(
            [
                c["batch"],
                f"{c['cold_ms']:.2f}",
                warm["n"],
                *[f"{warm[q]:.2f}" for q in ("p50", "p95", "p99")],
                f"{c['ticks_per_s']:,.0f}",
                f"{c['rss_max_sample'] / 2**20:.1f}",
            ]
        )
    return f"""<section id="profile"><div class="tag">04 / CPU profile</div>
    <h2>How much work fits in a step?</h2>
    {
        table(
            "One synchronized optimizer update · milliseconds",
            ["Episodes", "Cold", "Warm n", "p50", "p95", "p99", "Valid ticks/s", "RSS MiB"],
            rows,
        )
    }
    <p>Each size starts with a fresh learner. Cold time excludes construction. RSS is the largest
    sampled process footprint, measured after each step. Changing the batch changes optimization,
    so this sweep is separate from the transport study. Each paired run keeps eight episodes per update.</p></section>"""


def render(base):
    for folder in RUNS:
        check = records.verify(base / folder)
        if not check["source_matches"]:
            raise ValueError(f"Source changed since {folder}. Render using the measured source.")
    replay, live, tune, limited = (records.read(base / k / "comparison.json") for k in RUNS[4:])
    probes = controls(records.read(base / "replay" / "plans.json"))
    info = records.read(base / "replay" / "run.json")
    machine = info["machine"]
    versions = info["versions"]
    ratios = [replay["paired"][c]["RS/R"]["median"] for c in ("noop", "learner")]
    ratios.append(live["paired"]["live"]["RS/R"]["median"])
    headline = ["Replay only", "Replay + QMIX", "Live + QMIX"]
    stats = "".join(f"<div><b>{n:.2f}×</b>{label}</div>" for label, n in zip(headline, ratios))
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <title>Fleet MARL · Systems and learning measurements</title>
    <style>{CSS}
    .stats{{display:flex;flex-wrap:wrap;gap:16px 58px;margin:18px 0 14px;font-size:.92rem}}
    .stats b{{font-size:2rem;color:#81e9cd;display:block;font-variant-numeric:tabular-nums}}
    @media print{{.stats b{{color:#17473f}}}}
    </style></head><body>
    <div class="hero"><header><div class="tag">Fleet MARL &nbsp; / &nbsp; M0–M1 &nbsp; / &nbsp; Linux CPU</div>
    <h1>How far does a faster replay path carry?</h1>
    <p>Median paired rate of Ray workers writing application-owned slots, relative to native Ray returns on the same machine</p>
    <div class="stats">{stats}</div>
    <p>Read the paired intervals below before picking a runtime. A fast replay read alone cannot establish faster learning.</p>
    <nav><a href="#transport">Transport</a><a href="#adapt">Adaptive delivery</a>
    <a href="#quality">Team scores</a><a href="#profile">CPU profile</a></nav></header></div>
    <main>{transport(replay, live, probes)}{tuning(base, {"tune": tune, "limited": limited})}
    {learning(base)}{profile(records.read(base / "cpu" / "profile.json"))}</main>
    <footer>Verified pilot · {escape(machine["cpu"])} · {escape(machine["os"])} {escape(machine["release"])}
    · Python {escape(machine["python"])} · Torch {escape(versions["torch"])} · Ray {escape(versions["ray"])}
    · {machine["torch_threads"]} Torch thread per worker · single node<br>
    Rebuild with <code>python scripts/report.py runs results/local.html</code> from the unpacked Linux evidence.
    No hosted accelerator measurements or site deployment claims.</footer></body></html>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("out", type=Path)
    a = parser.parse_args()
    html = render(a.base)
    with a.out.open("x", encoding="utf8") as f:
        f.write(html)
