"""Check local follow-up receipts and build the portable results viewer without rerunning a fit."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fleetbench import records
from fleetbench.world import Task, layout
from scripts import screen


def verify(root):
    names = []
    for manifest in sorted(root.rglob("manifest.json")):
        p = manifest.parent
        if not records.verify(p)["source_matches"]:
            raise ValueError(f"training source mismatch in {p.name}")
        run = records.read(p / "run.json")
        scripts = run.get("scripts", {}).copy()
        for key, name in [
            ("guard_sha256", "guard"),
            ("latency_sha256", "latency"),
            ("script_sha256", "latency"),
            ("probe", "qmix_probe"),
            ("pipeline", "pipeline"),
        ]:
            if key in run:
                scripts[name + ".py"] = run[key]
        if "script" in run:
            name = {
                "collapse": "collapse",
                "pipeline": "pipeline",
                "pipeline-small": "pipeline_size",
                "crossover": "crossover",
            }.get(p.name, "deploy" if p.parent.name == "deploy" else "qmix_probe")
            scripts[name + ".py"] = run["script"]
        if p.name == "secondary":
            scripts["screen.py"] = records.read(p / "plan.json")["screen_sha256"]
        for key, digest in scripts.items():
            if Path(key).name != key or digest != records.sha(ROOT / "scripts" / key):
                raise ValueError(f"mismatched {key} in {p}")
        names.append(p.relative_to(root).as_posix())
    screen_report = records.read(ROOT / "results/screen.json")
    if screen_report["plan_sha256"] != records.sha(screen.PLAN) or screen_report[
        "secondary_files"
    ] != records.artifacts(root / "secondary"):
        raise ValueError("secondary evaluation receipts changed")
    first, second, _, _ = screen.preflight(root)
    references = records.read(root / "secondary/references.json")
    secondary = {k: records.read(root / "secondary" / (k + ".json"))["cases"] for k in second}
    if screen_report["screen"] != screen.describe(first, references) or screen_report[
        "extension"
    ] != screen.describe(second, references, secondary):
        raise ValueError("learning results changed")
    return names


def pack_routes(path):
    """Store a cell id per tick. Independent runs can share a cell in this overlay."""
    grouped = {}
    for line in path.read_text().splitlines():
        r = json.loads(line)
        route = r["team"]
        label = r["policy"].removeprefix("qmix-").removesuffix("-512")
        group = grouped.setdefault(label, {}).setdefault(str(route["scenario"]), [])
        if route["agent"] != len(group):
            raise ValueError("incorrect order in recorded routes")
        packed = [9 * route["goal"][0] + route["goal"][1]]
        for mode in ("team", "masked", "isolated"):
            v = r[mode]
            packed.append(
                [
                    [9 * i + j for i, j in v["path"]],
                    "".join("s" if e == "wait" else e[0] for e in v["events"]),
                    v["arrival"],
                ]
            )
        group.append(packed)
    if len(grouped) != 6 or any(
        len(s) != 100 or any(len(g) != 4 for g in s.values()) for s in grouped.values()
    ):
        raise ValueError("incomplete validation routes")
    return grouped


def dashboard(root):
    names = verify(root)
    report = records.read(ROOT / "results/screen.json")
    peer = records.read(root / "peer/summary.json")
    summary = records.read(root / "crossover/summary.json")
    budget = records.read(root / "budget/budget.json")
    if budget["paper"] != records.read(ROOT / "benchmarks/pogema.json"):
        raise ValueError("benchmark data changed")
    dispatch = {}
    port = {}
    for seed in (10, 11, 12):
        key = f"progress-{seed}-512/training.json"
        a, b = (records.read(root / f / key) for f in ("extension", "portable"))
        port[seed] = {k: a[k] == b[k] for k in ("digest", "actor_sha256", "validation")}
        for actor in ("progress", "spatial"):
            label = f"{actor}-{seed}"
            d = root / "deploy" / label
            if records.read(d / "run.json")["actor"] != peer[label + "-512"]["actor"]:
                raise ValueError("dispatch actor changed")
            dispatch[label] = [
                {k: v for k, v in r.items() if k != "times_ms"}
                for r in records.read(d / "dispatch.json")["samples"]
            ]
    compact = {
        "manifests": names,
        "peer": peer,
        "crossover": summary,
        "dispatch": dispatch,
        "portable": port,
        "budget": budget,
        "guard": records.read(root / "guard/summary.json")["summary"],
        "latency": records.read(root / "latency/summary.json")["summary"],
    }
    routes = pack_routes(root / "peer/routes.jsonl")
    data = {
        "routes": routes,
        "board": layout(Task(), "val").ravel().tolist(),
        "learning": report["extension"],
        "ref": report["references"],
        "pipeline": summary["modes"],
        "dispatch": dispatch,
    }
    html = (ROOT / "scripts/viewer.html").read_text()
    encoded = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    return compact, html.replace("/*RECEIPTS*/", encoded)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("evidence", type=Path)
    p.add_argument(
        "--build", type=Path, help="fresh output directory, otherwise compare committed files"
    )
    a = p.parse_args()
    compact, html = dashboard(a.evidence)
    if a.build:
        a.build.mkdir(parents=True, exist_ok=False)
        records.write(a.build / "systems.json", compact)
        (a.build / "explorer.html").write_text(html, encoding="utf8")
    else:
        expected = ROOT / "results"
        if json.loads(json.dumps(compact)) != records.read(expected / "systems.json") or html != (
            expected / "explorer.html"
        ).read_text(encoding="utf8"):
            raise ValueError("release viewer or measurement summary changed")
    print(len(compact["manifests"]), "manifests checked", compact["portable"])
