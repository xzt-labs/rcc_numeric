#!/usr/bin/env sh
set -eu

ROOT="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
CXX="${CXX:-g++}"
BUILD_DIR="$(mktemp -d "${TMPDIR:-/tmp}/rcc_numeric-tests.XXXXXX")"
trap 'rm -rf "$BUILD_DIR"' EXIT HUP INT TERM

for suite in tensor operations integer_overflow integer_reductions core_boundaries dtype_conversion dtype_promotion scalar_promotion shape_manipulation axis_manipulation linalg nn autograd optim losses checkpoint serialization training modules layers_training runtime data sampling tokenizer qwen3_safetensors qwen3_math_fixtures
do
    source="$ROOT/tests/test_${suite}.cpp"
    binary="$BUILD_DIR/test_${suite}"

    printf '\n===== COMPILANDO test_%s =====\n' "$suite"
    if [ "$suite" = tokenizer ]; then
        ICU_CFLAGS="$(pkg-config --cflags icu-i18n)"
        ICU_LIBS="$(pkg-config --libs icu-i18n)"
        # shellcheck disable=SC2086
        "$CXX" -std=c++17 -Wall -Wextra -Wpedantic \
            -I "$ROOT/include" $ICU_CFLAGS "$source" -o "$binary" $ICU_LIBS
    else
        "$CXX" -std=c++17 -Wall -Wextra -Wpedantic \
            -I "$ROOT/include" "$source" -o "$binary"
    fi

    printf '===== EJECUTANDO test_%s =====\n' "$suite"
    if [ "$suite" = qwen3_math_fixtures ]; then
        "$binary" "$ROOT/tests/fixtures/qwen3_math_reference.json"
    else
        "$binary"
    fi
done

python3 "$ROOT/scripts/verify_qwen3_math_fixtures.py" "$ROOT/tests/fixtures/qwen3_math_reference.json"

printf '\nTODAS LAS SUITES RCC: OK\n'
