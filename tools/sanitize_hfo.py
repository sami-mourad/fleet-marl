"""Prepare the two RC2 HFO recordings and bundle the simulator notices.

Only the reviewed input is accepted. New captures require a fresh inventory of
fields and logs. Synthetic IDs are labels, never live launch instructions.
"""

import argparse
import hashlib
import io
import json
import re
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ORIGINAL = "01436fed45d6f46eef8323ebcef45347c2de0236360b786561f10699f187a0e4"
STAMP = (2000, 1, 1, 0, 0, 0)
GAME_DATE = re.compile(rb"(?m)^\t\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}$")


# Leave notices outside the two matrix manifests so each study remains independently verifiable.
NOTICES = (
    "LICENSE",
    "controls/hfo/NOTICE.md",
    "controls/hfo/HFO-LICENSE",
    "controls/hfo/sources.json",
    "controls/hfo/licenses/LGPL-3.0.txt",
    "controls/hfo/licenses/GPL-3.0.txt",
)


def manifest(files, root):
    return {
        key.removeprefix(root): hashlib.sha256(files[key]).hexdigest()
        for key in sorted(files)
        if key.startswith(root) and key != root + "manifest.json"
    }


def pretty(data):
    return (json.dumps(data, indent=2) + "\n").encode()


def session(files, root, old_port, new_port, pids):
    # Limit JSON changes to launcher and connection records. Leave the entire
    # body of step, warmup, failure and exit records byte-for-byte intact.
    key = root + "events.jsonl"
    lines = files[key].splitlines(keepends=True)
    start = json.loads(lines[0])
    args = start["args"]
    index = args.index("--port") + 1
    if start["kind"] != "start" or start["port"] != old_port or args[index] != str(old_port):
        raise ValueError(f"launch disagrees with plan in {key}")
    start["port"] = new_port
    args[index] = str(new_port)
    for i in range(start["n"] + 1):
        row = json.loads(lines[i]) if i else start
        if i and row["kind"] != "connect":
            raise ValueError(f"unexpected client record in {key}")
        row["pid"] = pids.setdefault(row["pid"], 9_000_001 + len(pids))
        lines[i] = (json.dumps(row, separators=(",", ":")) + "\n").encode()
    files[key] = b"".join(lines)

    # The launcher echoes the overridden port. Config files retain the
    # simulator's static defaults, which are independent of these sessions.
    key = root + "server.out"
    before = f"server_port={old_port},".encode()
    after = f"server_port={new_port},".encode()
    log, dates = GAME_DATE.subn(b"\t[wall clock removed]", files[key])
    if dates != 1 or log.count(before) != start["n"]:
        raise ValueError(f"unexpected server log in {key}")
    files[key] = log.replace(before, after)


def repack(original: Path, output: Path):
    raw = original.read_bytes()
    if hashlib.sha256(raw).hexdigest() != ORIGINAL:
        raise ValueError("expected the original RC2 HFO evidence ZIP")
    with ZipFile(io.BytesIO(raw)) as src:
        files = {key: src.read(key) for key in src.namelist()}
        if len(files) != len(src.namelist()):
            raise ValueError("duplicate members")

    pids = {}
    first_port = json.loads(files["hfo-evidence/first/plan.json"])["port"]
    for run in ("first", "repeat"):
        root = f"hfo-evidence/{run}/"
        if manifest(files, root) != json.loads(files[root + "manifest.json"]):
            raise ValueError(f"invalid input manifest for {run}")
        plan = json.loads(files[root + "plan.json"])
        old = plan["port"]
        new = plan["port"] = 20_000 + (old - first_port)
        for i, name in enumerate(plan["matrix"]):
            session(files, f"{root}{name}/", old + 4 * i, new + 4 * i, pids)
        files[root + "plan.json"] = pretty(plan)
        files[root + "manifest.json"] = pretty(manifest(files, root))

    source = Path(__file__).resolve().parents[1]
    for path in NOTICES:
        files["hfo-evidence/notices/" + path] = (source / path).read_bytes()

    target = io.BytesIO()
    with ZipFile(target, "w") as dst:
        for name in sorted(files):
            info = ZipInfo(name, STAMP)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            dst.writestr(info, files[name], compress_type=ZIP_DEFLATED, compresslevel=9)
    with ZipFile(target) as check:
        if check.namelist() != sorted(files) or any(check.read(k) != v for k, v in files.items()):
            raise ValueError("archive verification failed")
    with output.open("xb") as f:
        f.write(target.getbuffer())
    digest = hashlib.sha256(target.getbuffer()).hexdigest()
    print(f"HFO {len(files)} members, {len(pids)} process labels, archive SHA-256 {digest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path, help="Trusted RC2 HFO evidence ZIP")
    parser.add_argument("output", type=Path, help="New file for the normalized archive")
    args = parser.parse_args()
    repack(args.original, args.output)
