#!/usr/bin/env sh
set -eu

ROOT="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
CXX="${CXX:-g++}"
BUILD_DIR="$(mktemp -d "${TMPDIR:-/tmp}/rcc_numeric-sanitizers.XXXXXX")"
trap 'rm -rf "$BUILD_DIR"' EXIT HUP INT TERM

for suite in tensor operations integer_overflow integer_reductions core_boundaries dtype_conversion dtype_promotion scalar_promotion shape_manipulation axis_manipulation linalg nn autograd losses optim checkpoint serialization training modules layers_training runtime data sampling qwen3_safetensors
do
    source="$ROOT/tests/test_${suite}.cpp"
    binary="$BUILD_DIR/test_${suite}_sanitized"

    printf '\n===== SANITIZERS: test_%s =====\n' "$suite"
    if [ "$suite" = tokenizer ]; then
        ICU_CFLAGS="$(pkg-config --cflags icu-i18n)"
        ICU_LIBS="$(pkg-config --libs icu-i18n)"
        # shellcheck disable=SC2086
        "$CXX" -std=c++17 -Wall -Wextra -Wpedantic \
            -fsanitize=address,undefined -fno-omit-frame-pointer -g \
            -I "$ROOT/include" $ICU_CFLAGS "$source" -o "$binary" $ICU_LIBS
    else
        "$CXX" -std=c++17 -Wall -Wextra -Wpedantic \
            -fsanitize=address,undefined -fno-omit-frame-pointer -g \
            -I "$ROOT/include" "$source" -o "$binary"
    fi
    "$binary"
done

printf '\nTODAS LAS SUITES ASAN/UBSAN: OK\n'
