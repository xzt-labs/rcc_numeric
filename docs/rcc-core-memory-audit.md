# RCC Core — auditoría de memoria y almacenamiento (A2)

**Rama:** `codex/ai-engine-core`  
**Alcance:** `include/rcc/tensor.hpp`, almacenamiento compartido, offsets, vistas, copias y materialización.  
**Estado:** implementación parcial corregida; validación de compilación/ejecución pendiente para el HEAD actual.

## 1. Modelo de almacenamiento confirmado

- Cada Tensor posee un `shared_ptr<vector<T>>`; las vistas y copias shallow comparten el mismo vector.
- Shape y strides describen la vista lógica; strides se expresan en bytes y offset en elementos.
- `at()` calcula el offset lógico y comprueba rango y almacenamiento.
- El constructor de vistas comprueba storage no nulo, rango shape/strides, offset, strides válidos y posición máxima alcanzable para vistas no vacías.
- El vector estándar proporciona alineación para `T`; no existe promesa de alineación SIMD.
- Las asignaciones usan el allocator estándar de `std::vector`; `std::bad_alloc` se propaga. No hay pool ni workspace reutilizable.
- La mutación concurrente de aliases no está sincronizada y queda fuera del contrato.

## 2. Hallazgo A2-MEM-001 — slice vacío al final de una vista escalonada

**Reproducción estática:** una vista de un tensor de 10 elementos con step 9 contiene los elementos lógicos 0 y 9. Crear un slice vacío en el índice lógico final calculaba un offset físico adicional de 9 strides, fuera del vector original, aunque el resultado no contenía elementos. También podía fallar al cortar un eje no vacío de un tensor cuyo otro eje ya era cero: el resultado seguía vacío, pero el offset avanzaba dentro de un storage sin elementos.

**Corrección:** cuando el producto de dimensiones del resultado es cero, se conserva el offset y los strides de la vista padre. Solo se calcula el nuevo stride y offset cuando el resultado completo contiene al menos un elemento.

**Prueba añadida:** `tests/test_tensor.cpp`, caso `empty_sparse_end`; verifica slices vacíos al final de una vista escalonada al cortar un eje no vacío de un tensor con storage vacío, y en un slice que conserva otra dimensión vacía; todos permanecen vacíos y no escriben fuera del storage.

## 3. Copias y ownership

- La copia ordinaria conserva semántica shallow; la prueba modifica la copia y comprueba que el origen observa el cambio.
- Se añadió `Tensor::clone()`: siempre crea almacenamiento independiente, row-major y copia el contenido lógico. A diferencia de `contiguous()`, no devuelve un alias cuando el origen ya es contiguo.
- La prueba modifica el clone y comprueba que el origen permanece intacto.
- Se añadió una prueba que devuelve una vista desde una función cuyo Tensor de origen se destruye; la vista continúa siendo legible y escribible porque conserva el shared ownership.
- Se añadió una comprobación de alineación de un puntero de almacenamiento para `alignof(float)`.

## 4. Semántica de APIs de memoria

| API | Garantía |
|---|---|
| Copia ordinaria de Tensor | Shallow; comparte storage |
| Vista (`slice`, `transpose`, ejes) | Comparte storage y conserva su vida útil |
| `contiguous()` sobre layout contiguo | Devuelve un handle shallow |
| `contiguous()` sobre layout no contiguo | Materializa storage independiente row-major |
| `clone()` | Siempre materializa storage independiente row-major |
| `fill()` | Mutación visible por todos los aliases |
| `data_ptr()` | Solo layout contiguo; nullptr para tensor vacío |
| Fallo de asignación | Propaga `std::bad_alloc` |

No existen actualmente operaciones aritméticas in-place que requieran política adicional de overlap. No se introduce una API in-place en A2.

## 5. Cobertura y pendientes de aceptación

Pruebas ampliadas en `tests/test_tensor.cpp`:

- copia shallow y aliasing;
- movimiento del handle sin alterar la dirección del storage;
- `contiguous()` conserva aliasing en layouts ya contiguos y materializa en layouts no contiguos;
- `data_ptr()` devuelve nullptr para storage vacío y apunta al primer elemento lógico para slices contiguos con offset;
- composición permute → slice → contiguous, con comprobación de direccionamiento, aliasing y copia independiente;
- clone independiente;
- vida de una vista tras destruir el Tensor de origen;
- slice vacío al final de una vista escalonada;
- alineación estándar del storage;
- cobertura existente de vistas anidadas, mutación compartida, vistas no contiguas, materialización y storage vacío.

Pendiente antes de cerrar A2:

- ejecutar la suite y ASan/UBSan sobre el HEAD actual;
- no se introduce allocator inyectable: el allocator estándar no se reemplaza solo para simular `bad_alloc`; la garantía contractual es propagar `std::bad_alloc`;
- la validación estática de offsets/span y composición de vistas se implementa en A3 y se cubre con pruebas A2/A3;
- ejecutar las pruebas ampliadas y sanitizadores en un runner funcional GCC/Clang.

**No se declara A2 terminado:** los cambios están en GitHub, pero no se han ejecutado las pruebas del HEAD actual en un entorno de compilación.


## 6. Ampliación A2 — pruebas de ownership y punteros

En `tests/test_tensor.cpp` se añadieron regresiones para move construction, `contiguous()` shallow cuando el layout ya es contiguo, `data_ptr()` nulo en tensores vacíos, puntero ajustado por offset en slices contiguos y composición `permute → slice → contiguous`. Estas pruebas verifican la separación entre handle, storage compartido y materialización independiente.

**Criterio de cierre:** implementación y cobertura añadida; aceptación de ejecución sigue pendiente hasta que las suites GCC/Clang y ASan/UBSan se ejecuten con logs válidos. No se declara A2 validado todavía.
