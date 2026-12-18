#!/bin/sh
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
WORK=$(mktemp -d "${TMPDIR:-/tmp}/rcc-cmake-version.XXXXXX")
trap 'rm -rf "$WORK"' EXIT HUP INT TERM

PREFIX="$WORK/prefix"

cmake -S "$ROOT" -B "$WORK/build" \
    -DCMAKE_BUILD_TYPE=Release \
    -DRCC_BUILD_TESTS=OFF \
    -DRCC_BUILD_BENCHMARKS=OFF
cmake --build "$WORK/build" --parallel 2
cmake --install "$WORK/build" --prefix "$PREFIX"

check_version() {
    version=$1
    expected=$2
    build_dir="$WORK/consumer-$version"
    log="$WORK/$version.log"

    if cmake -S "$ROOT/tests/package_consumer" -B "$build_dir" \
        -DCMAKE_PREFIX_PATH="$PREFIX" \
        -DREQUESTED_RCC_VERSION="$version" >"$log" 2>&1; then
        actual=ACCEPTED
    else
        actual=REJECTED
    fi

    printf '%s: %s (expected: %s)\n' "$version" "$actual" "$expected"

    if [ "$actual" != "$expected" ]; then
        cat "$log"
        return 1
    fi
}

check_version 0.2.0 ACCEPTED
check_version 0.1.0 ACCEPTED
check_version 0.2.1 REJECTED
check_version 0.3.0 REJECTED
check_version 1.0.0 REJECTED

echo "CMAKE VERSION COMPATIBILITY: OK"
