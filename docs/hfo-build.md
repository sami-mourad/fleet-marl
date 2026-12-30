# Build the headless HFO probe

![Roster identity, server receipt and accepted action counters](visuals/guides/hfo.svg)

This Linux build uses the [HFO](https://github.com/LARG/HFO/tree/b8b2a1d462823c6732f4d5581aa7fe2e371d55cb), [librcsc](https://github.com/mhauskn/librcsc/tree/d2227580bdb56c4a6bee2b7f020b1bd2c52f4612) and [rcssserver](https://github.com/mhauskn/rcssserver/tree/82212ee4523f21038ae8263c2bb598a604a55171) revisions in the [source lock](../controls/hfo/sources.json). The [builder](../scripts/hfo_build.py) verifies archive lengths, SHA-256 digests and commit-specific directory names. It also checks the local patch digest before applying the patch with zero fuzz. No moving branches, prebuilt teams or GUI are used.

## Prepare a Linux host

Run from a checkout whose absolute path has no whitespace. The upstream launcher splits paths into command arguments. Use Python 3.12 with NumPy. The project's [CPU environment](reproduce.md) already provides both. The native build uses only the Python standard library.

A conventional Ubuntu 24.04 development host can use these packages. This option selects the versions currently in the configured repositories.

```bash
sudo apt-get update
sudo apt-get install build-essential cmake ninja-build patch mawk flex libfl-dev m4 bison \
    libboost-system-dev libboost-filesystem-dev zlib1g-dev python3.12 python3.12-venv
```

For a separate minimal Python environment, run the following in a fresh directory under the checkout.

```bash
python3.12 -m venv .venv-hfo
source .venv-hfo/bin/activate
python -m pip install numpy==2.5.5
```

The reference run used Ubuntu 24.04 amd64, GCC 13.3, CMake 3.28.3, Ninja 1.11.1, Boost 1.83, zlib 1.3 and Flex 2.6.4. The host [package versions](../controls/hfo/toolchain.txt) and [additional packages](../controls/hfo/deps-packages.txt) record the exact builds. Other environments may yield different binaries. Older CMake project declarations can trigger compatibility warnings with this reference toolchain.

## Build and check the client

Use a new output directory for each build. The example uses five compiler workers. Reduce this on a memory-constrained machine. A previous failed build remains available for diagnosis.

```bash
python scripts/hfo_build.py runs/hfo --jobs 5
PYTHONPATH="$PWD/runs/hfo/src/HFO" python -B - <<'PY'
import hfo
for symbol in ("fleetCycle", "fleetSide", "HFO_new", "HFO_del"):
    getattr(hfo.hfo_lib, symbol)
print(hfo.hfo_lib._name)
PY
```

By default the builder fetches the three source archives over HTTPS from GitHub. For an offline build with prepared dependencies, place the three exact archives in a directory named `archives` as `HFO.tar.gz`, `librcsc.tar.gz` and `rcssserver.tar.gz`. Supply that directory explicitly. A missing or changed archive stops the build without a network fallback.

```bash
python scripts/hfo_build.py runs/hfo-offline --cache archives --jobs 5
```

In either build, the HFO root is the output directory's `src/HFO` subdirectory. It includes `bin/rcssserver`, `bin/teams/base/sample_player`, team configurations, the Python wrapper and `hfo/libhfo_c.so`. The [local probe](../scripts/hfo_live.py) accepts this root and a fresh output directory. It needs access to local UDP sockets. For example, after the first build, start a single-client smoke run.

```bash
python scripts/hfo_live.py runs/hfo/src/HFO runs/hfo-single --n 1 --steps 20
```

The build receipt `build.json` records the pins, patch, builder hash, versions, CMake options, targets and hashes of the three binary products and five launcher or wrapper files. File keys are relative to the HFO root. Native artifacts may embed build paths, so archive the receipt for the binaries actually tested. Exact input hashes check byte integrity, while publisher trust relies on the source of the lock.

## Reproduce the reference package overlay without root

This optional alternative supplies local Boost, Flex, Bison, M4 and zlib development files. Start with the compiler, CMake, Ninja, patch, AWK, Python, APT, dpkg and system zlib runtime from the [host list](../controls/hfo/toolchain.txt). Use a matching amd64 Ubuntu host with the indicated zlib runtime and APT indices for noble, noble-updates and universe. The [prefix helper](../controls/hfo/ubuntu-prefix.sh) downloads only the listed versions and verifies all 13 [package checksums](../controls/hfo/deps-SHA256SUMS). It extracts files under the selected directory, leaving the system package database unchanged.

```bash
mkdir -p runs
bash controls/hfo/ubuntu-prefix.sh runs/hfo-deps
source runs/hfo-deps/env.sh
python scripts/hfo_build.py runs/hfo-local --cache archives --jobs 6
```

A local package cache can be supplied as the second argument to the prefix helper. Use the exact filenames listed in the checksum file. Older package versions can leave active mirrors, so preserve the checked package cache and source archives when reproducing a build later.

## Local changes and provenance

The [patch](../controls/hfo/pinned.patch) replaces upstream external project fetches with the locked sibling trees, uses C++11 in the server, fixes invalid stream insertions and adds a missing standard header. The server's default IPv4 bind address is loopback. This diagnostic build targets clients on the same host.

The wrapper exposes side and cycle. Setting `FLEET_TRACE` enables monotonic timestamps at HFO step entry, observation, return, nested refresh and disconnect. The librcsc hook logs send attempts. Server instrumentation records received player commands before parsing, the prior busy flag, changes to dash and turn counts after parsing, and counters at the done barrier. A client send alone cannot establish server execution. Legacy feature ordering, player motion and the three terminal refresh steps are preserved.

The [file-by-file notice](../controls/hfo/NOTICE.md) accompanies the patch. The checkout includes the [HFO license](../controls/hfo/HFO-LICENSE), [LGPL v3](../controls/hfo/licenses/LGPL-3.0.txt) and [GPL v3](../controls/hfo/licenses/GPL-3.0.txt). For the other source trees see [librcsc COPYING.LESSER](https://github.com/mhauskn/librcsc/blob/d2227580bdb56c4a6bee2b7f020b1bd2c52f4612/COPYING.LESSER) and [rcssserver COPYING.LESSER](https://github.com/mhauskn/rcssserver/blob/82212ee4523f21038ae8263c2bb598a604a55171/COPYING.LESSER). The package overlay and upstream archives remain local build inputs.
