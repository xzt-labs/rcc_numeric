#!/usr/bin/env sh
set -eu
ROOT="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
MODEL_DIR="\${1:-$ROOT/models/qwen3-0.6b/artifacts}"
CXX="\${CXX:-g++}"
FIXTURE_HEADER="$ROOT/tests/fixtures/qwen3-0.6b-tokenizer-reference.hpp"
SOURCE="$ROOT/tests/test_qwen3_tokenizer_differential.cpp"
BUILD_DIR="$(mktemp -d "\${TMPDIR:-/tmp}/rcc-qwen3-tokenizer.XXXXXX")"
trap 'rm -rf "$BUILD_DIR"' EXIT HUP INT TERM
if [ ! -f "$FIXTURE_HEADER" ]; then
    echo "Falta $FIXTURE_HEADER; genera primero los fixtures oficiales." >&2
    exit 2
fi
for artifact in vocab.json merges.txt; do
    if [ ! -f "$MODEL_DIR/$artifact" ]; then
        echo "Falta artefacto local: $MODEL_DIR/$artifact" >&2
        exit 2
    fi
done
ICU_CFLAGS="$(pkg-config --cflags icu-i18n)"
ICU_LIBS="$(pkg-config --libs icu-i18n)"
# shellcheck disable=SC2086
"$CXX" -std=c++17 -O2 -Wall -Wextra -Wpedantic \
    -I "$ROOT/include" -I "$ROOT/tests" $ICU_CFLAGS \
    "$SOURCE" -o "$BUILD_DIR/test_qwen3_tokenizer_differential" $ICU_LIBS
"$BUILD_DIR/test_qwen3_tokenizer_differential" "$MODEL_DIR"
