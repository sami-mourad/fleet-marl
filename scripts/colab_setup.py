"""Build an isolated Linux worker without touching notebook kernel packages."""

import argparse
import os
import subprocess
import sys
import venv
from pathlib import Path


def commands(destination, device, ray=False):
    if device not in ("cpu", "cuda", "tpu"):
        raise ValueError("invalid accelerator")
    worker = destination / "bin" / "python"
    pip = [str(worker), "-I", "-m", "pip"]
    index = "cu126" if device == "cuda" else "cpu"
    packages = ["-r", "requirements-ray.txt" if ray else "requirements.txt"]
    if device == "tpu":
        packages.append("torch_xla[tpu]==2.9.0")
    return [
        [sys.executable, "-I", "-m", "pip", "--python", str(worker), "install", "pip"],
        [
            *pip,
            "install",
            "--index-url",
            f"https://download.pytorch.org/whl/{index}",
            "torch==2.9.0",
        ],
        [*pip, "install", *packages],
        [*pip, "check"],
    ]


def install(destination, device, ray=False):
    if not sys.platform.startswith("linux") or not (3, 11) <= sys.version_info[:2] <= (3, 13):
        raise RuntimeError("Use a Linux runtime with CPython 3.11–3.13.")
    destination = destination.resolve()
    destination.mkdir(parents=True, exist_ok=False)
    env = os.environ.copy()
    for key in ["PYTHONPATH", "PYTHONHOME", "PIP_TARGET", "PIP_USER", "PIP_PREFIX"]:
        env.pop(key, None)
    env.update(PYTHONNOUSERSITE="1", PIP_NO_CACHE_DIR="1")
    venv.EnvBuilder(with_pip=False).create(destination)
    for command in commands(destination, device, ray):
        subprocess.run(command, check=True, env=env, cwd=Path(__file__).resolve().parents[1])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("destination", type=Path)
    p.add_argument("device", choices=["cpu", "cuda", "tpu"])
    p.add_argument("--ray", action="store_true")
    args = p.parse_args()
    install(args.destination, args.device, args.ray)
