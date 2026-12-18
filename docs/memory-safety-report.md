# Informe: auditoría de seguridad de memoria y strides

## Alcance

- Rama: `codex/tensor-memory-safety`
- Base: `codex/swapaxes-moveaxis`
- PR: https://github.com/Xero-29/rcc_numeric/pull/2

Esta rama continúa el trabajo de manipulación de ejes. No modifica `main` y no fusiona ninguna PR.

## Cambios

- Se eliminó el uso de `const_cast` en `at() const`; ambas sobrecargas reutilizan un cálculo de offset de solo lectura.
- El cálculo de índices valida el rango y que cada stride sea no negativo y divisible por `sizeof(T)`.
- El constructor privado de vistas valida almacenamiento no nulo, igualdad de rangos de shape/strides, offset representable y límites máximos alcanzables de vistas no vacías. Para vistas vacías no calcula offsets de elementos inexistentes.
- `checked_product()` detecta primero cualquier dimensión cero, evitando falsos desbordamientos en formas vacías como `{SIZE_MAX, 2, 0}`.
- Se añadieron pruebas de acceso const, overflow del producto de dimensiones, strides de slice desbordados y formas vacías con dimensiones grandes.
- GitHub Actions ejecuta las seis suites y `test_tensor` con AddressSanitizer y UndefinedBehaviorSanitizer.

## Archivos modificados respecto a la rama base

- `.github/workflows/cpp-tests.yml`
- `docs/memory-safety-report.md`
- `include/rcc/tensor.hpp`
- `tests/test_tensor.cpp`

## Validación local

Ejecutada por el usuario desde la raíz del repositorio el 17-12-2026:

- `sh tests/run_all.sh`: **TODAS LAS SUITES RCC: OK**. Pasaron las seis suites: tensor, operations, dtype promotion, scalar promotion, shape manipulation y axis manipulation.
- Compilación y ejecución de `tests/test_tensor.cpp` con `-fsanitize=address,undefined`: **TODAS LAS PRUEBAS TENSOR: OK**. No se reportaron diagnósticos de ASan ni UBSan.

Comando de sanitizadores:

```bash
g++ -std=c++17 -Wall -Wextra -Wpedantic -fsanitize=address,undefined -fno-omit-frame-pointer -g -I include tests/test_tensor.cpp -o /tmp/test_tensor_sanitized && /tmp/test_tensor_sanitized
```

## Validación remota

GitHub Actions para el HEAD de la rama validado, `f454df793eafad2462a9b47dc02565ca94a3d2e7`:

- Ejecución: https://github.com/Xero-29/rcc_numeric/actions/runs/50135613986
- `test-suites`: success
- `axis-sanitizers`: success
- `tensor-sanitizers`: success

## Revisión del alcance

Comparación de `codex/swapaxes-moveaxis` con `codex/tensor-memory-safety`:

- 12 commits por delante, 0 por detrás.
- Cambios limitados a los cuatro archivos enumerados arriba.
- La PR #2 sigue abierta en estado draft y usa como base la rama de la PR #1.

## Restricciones

- No se modificó `main`.
- No se fusionó la PR #1 ni la PR #2.
- No se amplió la API pública del tensor.
