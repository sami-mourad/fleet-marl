"""Run the bounded local HFO matrix. All invocations use independent work directories."""

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import hfo_build, hfo_live

SEEDS = (37, 61, 83)
PLAN = ROOT / "docs/hfo-plan.md"


def matrix():
    runs = {"single": {"n": 1}, "pair": {"n": 2}, "stationary": {"still": True}}
    for seed in SEEDS:
        for name, variant in [
            ("cross", {}),
            ("reverse", {"reverse": True}),
            ("late", {"late": 80}),
            ("quiet", {"trace": False}),
        ]:
            runs[f"{name}-{seed}"] = {"seed": seed, "steps": 235, **variant}
    runs["repeat-37"] = {"steps": 235}
    for seed in SEEDS:
        for delay in (0, 180):
            runs[f"async-{seed}-{delay}"] = {
                "seed": seed,
                "steps": 40,
                "asynchronous": True,
                "late": delay,
            }
    runs["withheld"] = {"steps": 6, "withhold": True}
    return runs


def sources():
    return {
        p.name: hfo_build.sha(p)
        for p in [Path(__file__), Path(hfo_live.__file__), ROOT / "scripts/hfo_roster.py", PLAN]
    }


def check_recipe(info):
    source_file = ROOT / "controls/hfo/sources.json"
    local_lock = json.loads(source_file.read_text())
    flags = list(hfo_build.FLAGS)
    if (
        info.get("lock") != local_lock
        or info.get("lock_sha256") != hfo_build.sha(source_file)
        or hfo_build.sha(source_file.with_name("pinned.patch")) != local_lock["patch_sha256"]
        or info.get("builder_sha256") != hfo_build.sha(Path(hfo_build.__file__))
        or info.get("targets") != list(hfo_build.TARGETS)
        or info.get("generator") != "Ninja"
        or info.get("cmake_flags") not in (flags, flags + ["-DZLIB_ROOT=$HFO_DEPS"])
    ):
        raise ValueError("wrong build lock or builder")


def verify_build(build):
    info = json.loads((build / "build.json").read_text())
    check_recipe(info)
    app = build / "src/HFO"
    if {file: hfo_build.sha(app / file) for file in hfo_build.PRODUCTS} != info["files"]:
        raise ValueError("HFO binary or wrapper changed")
    return app


def manifest(out):
    return {
        str(p.relative_to(out)): hfo_build.sha(p)
        for p in sorted(out.rglob("*"))
        if p.is_file() and p != out / "manifest.json"
    }


def execute(build, out, port):
    if not 1024 <= port <= 65533 - 4 * (len(matrix()) - 1):
        raise ValueError("not enough UDP ports")
    app = verify_build(build.resolve())
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(build / "build.json", out / "build.json")
    (out / "plan.json").write_text(
        json.dumps({"matrix": matrix(), "sources": sources(), "port": port}, indent=2) + "\n"
    )
    for i, (name, params) in enumerate(matrix().items()):
        path = out / name
        try:
            hfo_live.run(app, path, port + 4 * i, **params)
        except TimeoutError as exc:
            if name != "withheld" or "client barrier" not in str(exc):
                raise
            events = list(map(json.loads, (path / "events.jsonl").read_text().splitlines()))
            if (
                len(events) < 3
                or events[-3]["kind"] != "withhold"
                or events[-3]["seq"] != 4
                or events[-3]["unum"] != 11
                or events[-2]["kind"] != "failure"
                or events[-2]["type"] != "TimeoutError"
                or events[-1]["kind"] != "exit"
            ):
                raise
            print("Withheld submission stopped by the watchdog", flush=True)
        else:
            if name == "withheld":
                raise ValueError("missing participant went undetected")
        # Strip machine-specific prefixes in the upstream launcher and config log.
        for file in path.glob("server.*"):
            file.write_bytes(
                file.read_bytes()
                .replace(str(app).encode(), b"$HFO")
                .replace(str(path).encode(), b"$RUN")
            )
        # Launcher errors on intentional SIGTERM are expected. Check that ports are free.
        hfo_live.ports(port + 4 * i)
    (out / "manifest.json").write_text(json.dumps(manifest(out), indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--port", type=int, default=36800)
    args = parser.parse_args()
    execute(args.build, args.out, args.port)
