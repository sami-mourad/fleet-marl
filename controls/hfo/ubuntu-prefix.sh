#!/usr/bin/env bash
# Optional rootless overlay of the measured Ubuntu 24.04 amd64 development packages.
set -eu
if (( $# < 1 || $# > 2 )); then
    echo "Usage: bash ubuntu-prefix.sh NEW_DIRECTORY [LOCAL_DEB_CACHE]" >&2
    exit 2
fi
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
if [[ $(dpkg --print-architecture) != amd64 ]] ||
   [[ $(dpkg-query -W -f='${Version}' zlib1g:amd64) != 1:1.3.dfsg-3.1ubuntu2.3 ]]; then
    echo 'The overlay needs the recorded Ubuntu amd64 zlib runtime. See docs/hfo-build.md for the system package option.' >&2
    exit 1
fi
mkdir -- "$1"
base=$(cd -- "$1" && pwd -P)
if (( $# == 2 )); then
    cache=$(cd -- "$2" && pwd -P)
else
    cache="$base/debs"
    mkdir "$cache"
    mapfile -t packages < "$here/deps-packages.txt"
    (cd "$cache" && apt-get download "${packages[@]}")
fi
(cd "$cache" && sha256sum --check "$here/deps-SHA256SUMS")
mkdir "$base/deps"
while read -r digest filename; do
    dpkg-deb -x "$cache/$filename" "$base/deps"
done < "$here/deps-SHA256SUMS"
ln -s /usr/lib/x86_64-linux-gnu/libz.so.1 "$base/deps/usr/lib/x86_64-linux-gnu/libz.so.1.3"
cp "$here/env.sh" "$base/env.sh"
