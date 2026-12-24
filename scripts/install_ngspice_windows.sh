#!/usr/bin/env bash

set -euo pipefail

readonly PREFIX="$(cygpath -u "$1")"
readonly PATCH_FILE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/ngspice-44.2-pwl-fmod.patch"

work_dir="$(mktemp -d)"
trap 'rm -rf "${work_dir}"' EXIT
cd "$work_dir"
curl --fail --location --retry 3 --output ngspice-44.2.tar.gz \
    https://sourceforge.net/projects/ngspice/files/ng-spice-rework/old-releases/44.2/ngspice-44.2.tar.gz/download
echo 'e7dadfb7bd5474fd22409c1e5a67acdec19f77e597df68e17c5549bc1390d7fd  ngspice-44.2.tar.gz' | sha256sum --check
tar -xzf ngspice-44.2.tar.gz
cd ngspice-44.2
patch -f -F 0 -p1 < "$PATCH_FILE"
CFLAGS="-O2 -std=gnu17" ./configure --prefix="$PREFIX" \
    --enable-relpath --without-x --with-readline=no --with-fftw3=no \
    --disable-openmp --disable-xspice --disable-osdi
make -j"$(nproc)"
make install
