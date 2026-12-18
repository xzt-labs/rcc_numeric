#!/usr/bin/env sh
set -eu

ROOT="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
CXX="${CXX:-g++}"
BUILD_DIR="$(mktemp -d "${TMPDIR:-/tmp}/rcc_numeric-headers.XXXXXX")"
trap 'rm -rf "$BUILD_DIR"' EXIT HUP INT TERM

for header_path in "$ROOT"/include/rcc/*.hpp
do
    header="$(basename "$header_path")"
    source="$BUILD_DIR/header_check.cpp"
    printf '#include "rcc/%s"\nint main() { return 0; }\n' "$header" > "$source"
    printf '===== HEADER: %s =====\n' "$header"
    ICU_CFLAGS="$(pkg-config --cflags icu-i18n)"
    # shellcheck disable=SC2086
    "$CXX" -std=c++17 -Wall -Wextra -Wpedantic \
        -I "$ROOT/include" $ICU_CFLAGS -fsyntax-only "$source"
done

printf '\nTODOS LOS HEADERS AUTOCONTENIDOS: OK\n'
