#!/bin/sh
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
WORK=$(mktemp -d "${TMPDIR:-/tmp}/rcc-cmake-package.XXXXXX")
trap 'rm -rf "$WORK"' EXIT HUP INT TERM

cmake -S "$ROOT" -B "$WORK/build" \
    -DCMAKE_BUILD_TYPE=Release \
    -DRCC_BUILD_TESTS=OFF \
    -DRCC_BUILD_BENCHMARKS=OFF
cmake --build "$WORK/build" --parallel 2
cmake --install "$WORK/build" --prefix "$WORK/prefix"

cmake -S "$ROOT/tests/package_consumer" -B "$WORK/consumer-build" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_PREFIX_PATH="$WORK/prefix"
cmake --build "$WORK/consumer-build" --parallel 2
"$WORK/consumer-build/rcc_package_consumer"
