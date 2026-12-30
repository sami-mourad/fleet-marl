"""Build the headless HFO diagnostic stack from three verified source archives."""

import argparse
import hashlib
import io
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import urllib.request
from pathlib import Path

CONTROLS = Path(__file__).resolve().parents[1] / "controls/hfo"
TARGETS = ("hfo-c-lib", "sample_player", "rcssserver")
FLAGS = (
    "-DCMAKE_BUILD_TYPE=Release",
    "-DCMAKE_CXX_FLAGS_RELEASE=-O1 -DNDEBUG -w",
    "-DCMAKE_C_FLAGS_RELEASE=-O1 -DNDEBUG -w",
    "-DBoost_NO_BOOST_CMAKE=ON",
    "-DBoost_USE_STATIC_LIBS=ON",
    "-DBUILD_SOCCERWINDOW=OFF",
    "-DINSTALL_ADDITIONAL_TEAMS=OFF",
)
PRODUCTS = (
    "bin/rcssserver",
    "bin/teams/base/sample_player",
    "hfo/libhfo_c.so",
    "hfo/hfo.py",
    "bin/HFO",
    "bin/Trainer.py",
    "bin/Communicator.py",
    "bin/Teams.py",
)


def sha(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source_bytes(name, spec, cache):
    size = spec["bytes"]
    if cache is not None:
        with (cache / f"{name}.tar.gz").open("rb") as f:
            content = f.read(size + 1)
    else:
        url = f"https://codeload.github.com/{spec['owner']}/{name}/tar.gz/{spec['commit']}"
        with urllib.request.urlopen(url, timeout=90) as response:
            content = response.read(size + 1)
    if len(content) != size or hashlib.sha256(content).hexdigest() != spec["sha256"]:
        raise ValueError(f"archive differs from lock for {name}")
    return content


def prepare(root, cache, lock):
    patch = CONTROLS / "pinned.patch"
    if sha(patch) != lock["patch_sha256"]:
        raise ValueError("unexpected HFO patch digest")
    src = root / "src"
    src.mkdir()
    for name, spec in lock["repositories"].items():
        data = source_bytes(name, spec, cache)
        dirname = f"{name}-{spec['commit']}"
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
            for member in archive:
                if (
                    not (member.isreg() or member.isdir())
                    or not member.name.startswith(dirname + "/")
                    and member.name != dirname
                ):
                    raise ValueError(f"unexpected entry in {name}")
                archive.extract(member, src, filter="data")
        (src / dirname).rename(src / name)
    subprocess.run(["patch", "--batch", "--fuzz=0", "-p1", "-i", str(patch)], check=True, cwd=src)


def tool_version(name):
    return subprocess.check_output([name, "--version"], text=True).splitlines()[0]


def build(root, cache, jobs):
    if sys.platform != "linux":
        raise ValueError("the reference build targets Linux")
    lock_path = CONTROLS / "sources.json"
    lock = json.loads(lock_path.read_text())
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=False)
    prepare(root, cache, lock)
    app = root / "src/HFO"
    flags = list(FLAGS)
    deps = os.environ.get("HFO_DEPS")
    if deps:
        flags.append(f"-DZLIB_ROOT={deps}")
    config = subprocess.run(
        ["cmake", "-S", "src/HFO", "-B", "build", "-G", "Ninja", *flags],
        cwd=root,
        check=False,
        stdout=subprocess.PIPE,
        text=True,
    )
    print(config.stdout, flush=True)
    config.check_returncode()
    subprocess.run(
        ["cmake", "--build", "build", "--parallel", str(jobs), "--target", *TARGETS],
        cwd=root,
        check=True,
    )
    for origin, dest in (
        ("bin/rcssserver", "bin/rcssserver"),
        ("teams/base/sample_player", "bin/teams/base/sample_player"),
    ):
        shutil.copy2(root / "build" / origin, app / dest)
    versions = {tool: tool_version(tool) for tool in ("cmake", "ninja", "flex", "m4", "patch")}
    for tool, version in re.findall(
        r"The (C|CXX) compiler identification is ([^\n]+)", config.stdout
    ):
        versions[tool] = version
    for dep, version in re.findall(
        r'Found (Boost|ZLIB): .*?\(found version "([^"]+)"\)', config.stdout
    ):
        versions[dep] = version
    receipt = {
        "schema": 1,
        "lock": lock,
        "lock_sha256": sha(lock_path),
        "builder_sha256": sha(Path(__file__)),
        "versions": {**versions, "python": platform.python_version(), "arch": platform.machine()},
        "cmake_flags": [*FLAGS, *(["-DZLIB_ROOT=$HFO_DEPS"] if deps else [])],
        "generator": "Ninja",
        "targets": list(TARGETS),
        "files": {name: sha(app / name) for name in PRODUCTS},
    }
    with (root / "build.json").open("x") as stream:
        json.dump(receipt, stream, sort_keys=True, indent=2)
        stream.write("\n")
    print(f"Built {app}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new build directory")
    parser.add_argument("--cache", type=Path, help="read only local archives, no downloads")
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    build(args.output, args.cache, args.jobs)
