# RCC Core — Informe A3: Tensor, formas y vistas

**Estado de implementación:** completado en la rama de desarrollo.
**Estado de validación:** pendiente de ejecución CI/local; no se declara aceptación hasta disponer de logs.

## Alcance cerrado

A3 cierra la superficie Tensor comprometida en A1: shape, strides, offsets, acceso multidimensional, layout, vistas, reshape, slicing y transformaciones de ejes. No pretende replicar toda la API de NumPy.

## Cambios implementados

- El constructor interno valida alineación de strides, offsets y span físico con aritmética comprobada.
- Se rechazan strides negativos, strides cero en ejes de longitud mayor que uno y layouts solapados.
- `transpose(axes)` y `permute(axes)` producen vistas equivalentes; `swapaxes()` y `moveaxis()` mantienen semántica de vista.
- `reshape()` y `view()` son view-only: exigen contigüidad y comparten almacenamiento.
- `flatten()` siempre crea una copia row-major independiente.
- `ravel()` conserva aliasing cuando el tensor ya es contiguo y materializa el orden lógico row-major cuando no lo es.
- `expand_dims()` y `squeeze()` conservan la propiedad compartida del storage.
- `slice()` conserva storage y strides, usa step firmado estrictamente positivo y rechaza step cero/negativo; valida límites y overflow. Los strides negativos quedan rechazados por contrato.

## Decisiones explícitas de alcance

No forman parte de la API A1 y no bloquean A3: indexación por máscaras/índices avanzados, gather/scatter/take, concat/stack/split/chunk/repeat y broadcast views (`broadcast_to`/`expand`). Se excluyen para evitar ampliar el contrato sin especificación de aliasing y pruebas dedicadas. Podrán incorporarse mediante una ampliación explícita posterior.

## Pruebas añadidas

`tests/test_tensor.cpp` ahora cubre permute, flatten, ravel, view, aliasing, materialización y casos escalares/vacíos. Las suites existentes `test_shape_manipulation.cpp`, `test_axis_manipulation.cpp` y `test_core_boundaries.cpp` mantienen cobertura de ejes, slices, límites, storage, vistas no contiguas y broadcasting de índices.

## Validación requerida antes de aceptar A3

Desde la raíz del repositorio:

```bash
sh tests/check_headers.sh
sh tests/run_all.sh
sh tests/run_sanitizers.sh
cmake -S . -B build-strict -DCMAKE_BUILD_TYPE=Release -DRCC_WARNINGS_AS_ERRORS=ON
cmake --build build-strict --parallel 2
ctest --test-dir build-strict --output-on-failure
```

La workflow de GitHub también ejecuta GCC, Clang, ASan y UBSan. La presencia de pruebas no equivale a que hayan pasado: el cierre de ejecución queda pendiente de los resultados del HEAD final y de la prueba local del usuario.

## Archivos principales

- `include/rcc/tensor.hpp`
- `tests/test_tensor.cpp`
- `docs/rcc-core-api-contracts.md`
- `docs/rcc-core-remaining-checklist.md`
