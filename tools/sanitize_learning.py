"""Normalize the two historical POGEMA ZIP envelopes without touching their contents."""

import argparse
import hashlib
import io
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

# Pins refer to the original uploads, with the original ZIP member timestamps.
ORIGINALS = {
    "106e3c34aa5f619294a3f0a11bdb35b365853293f94acc29022662c662927d1b": "mixing",
    "d4dc084764f8ae810444cda609dcb4745df5b6cdfcec15415b20e485e509d556": "wall",
}
STAMP = (2000, 1, 1, 0, 0, 0)


def repack(original: Path, output: Path):
    raw = original.read_bytes()
    kind = ORIGINALS.get(hashlib.sha256(raw).hexdigest())
    if not kind:
        raise ValueError("expected the original RC2 mixing or wall evidence ZIP")
    target = io.BytesIO()
    with ZipFile(io.BytesIO(raw)) as src:
        names = sorted(src.namelist())
        if len(set(names)) != len(names):
            raise ValueError("duplicate members")
        with ZipFile(target, "w") as dst:
            for name in names:
                info = ZipInfo(name, STAMP)
                info.create_system = 3
                info.external_attr = 0o100644 << 16
                dst.writestr(info, src.read(name), compress_type=ZIP_DEFLATED, compresslevel=9)
        with ZipFile(target) as check:
            if check.namelist() != names or any(
                check.read(name) != src.read(name) for name in names
            ):
                raise ValueError("member contents changed")
    # Publish only after verification. Refuse to overwrite any existing file.
    with output.open("xb") as f:
        f.write(target.getbuffer())
    digest = hashlib.sha256(target.getbuffer()).hexdigest()
    print(f"{kind} {len(names)} unchanged payloads, archive SHA-256 {digest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path, help="Trusted RC2 wall or mixing evidence ZIP")
    parser.add_argument("output", type=Path, help="New file for the normalized archive")
    args = parser.parse_args()
    repack(args.original, args.output)
