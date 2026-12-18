# RCC Core — contratos de API y arquitectura

**Estado:** contrato de diseño aprobado para guiar la implementación; no significa que las APIs estén implementadas o validadas.
**Versión del contrato:** 1.0
**Lenguaje:** C++17
**Dtypes del Core:** `float32`, `float64`, `int32`, `int64`.

Este documento cierra el bloque A1 de la hoja operativa: delimita qué pertenece al núcleo matemático, inventaría las APIs públicas actuales, fija semánticas transversales y conecta cada requisito con sus pruebas. Los bloques A2–A9 implementarán y verificarán estos contratos.

## 1. Frontera del RCC Core

El Core matemático comprende:

1. Representación y almacenamiento de tensores.
2. Shape, strides, offsets, indexación y vistas.
3. Conversión y promoción de dtypes.
4. Broadcasting y operaciones elementales.
5. Reducciones estadísticas y aritméticas.
6. Álgebra lineal de tensores.
7. Seguridad numérica, errores y semántica IEEE-754.
8. Kernel CPU portable y sus optimizaciones equivalentes.

Autograd, módulos neuronales, pérdidas, optimizadores, datasets, checkpoints, tokenizer, loaders de modelos, runtime de generación y API Python son capas consumidoras del Core. Sus pruebas pueden detectar regresiones del Core, pero no sustituyen sus pruebas unitarias.

El Core no promete compatibilidad completa con NumPy, PyTorch ni otro framework. Cada API de compatibilidad futura deberá incorporarse mediante contrato explícito y pruebas propias.

## 2. Inventario público actual

El inventario se basa en los headers públicos existentes en `include/rcc/`. La tabla delimita la responsabilidad de cada header; la presencia de una función no implica que el bloque esté aceptado.

| Header | Responsabilidad pública |
|---|---|
| `tensor.hpp` | `Tensor<T>`, dtypes admitidos, construcción, shape/strides, size/nbytes, acceso, fill, contigüidad, materialización, conversión, reshape, slicing y transformaciones de ejes/vistas. |
| `operations.hpp` | Promoción tensor-tensor y tensor-escalar, broadcasting, índices de broadcasting, suma/resta/multiplicación/división, operaciones escalares y `sqrt`, `exp`, `log`. |
| `linalg.hpp` | `sum`, `mean`, `variance`, `stddev`, `min`, `max` y `matmul` vectorial, matricial y batched. |

Los demás headers (`autograd.hpp`, `nn.hpp`, `losses.hpp`, `optim.hpp`, `modules.hpp`, `data.hpp`, `checkpoint.hpp`, `runtime.hpp` y `sampling.hpp`) pertenecen a capas superiores. No se consideran parte de A1 ni se deben usar para ampliar silenciosamente el alcance del Core.

### 2.1 Inventario de Tensor

La superficie actual incluye:

- Construcción por shape y por shape + valores.
- Consultas: `dimensions()`, `size()`, `nbytes()`, `shape()`, `strides()`, `dtype()`.
- Conversión explícita: `astype<U>()`.
- Layout y datos: `is_contiguous()`, `contiguous()`, `clone()`, `data_ptr()`.
- Acceso y escritura: `at()`, `fill()`.
- Ejes: `transpose()`, `permute()`, `swapaxes()`, `moveaxis()`, `expand_dims()`, `squeeze()`.
- Forma: `reshape()`, `view()`, `flatten()`, `ravel()`.
- Subregiones: `slice()`

La auditoría A3 deberá contrastar este inventario con todas las declaraciones públicas y completar la documentación de cada overload y sus excepciones. Las operaciones no presentes —por ejemplo indexación avanzada, gather/scatter, concat/stack, split/chunk, repeat o broadcast_to— no se consideran APIs existentes ni se implementarán por suposición: su inclusión requerirá decisión de alcance y pruebas.

### 2.2 Inventario de operaciones

- Promoción: `promote_dtype_t`, `scalar_promote_dtype_t`, `division_dtype_t`, `scalar_division_dtype_t`, `unary_dtype_t`.
- Forma e índices: `broadcast_shape()`, `unravel_index()`, `broadcast_index()`.
- Tensor-tensor: `add()`, `subtract()`, `multiply()`, `divide()`.
- Tensor-escalar: overloads correspondientes de `add()`, `subtract()`, `multiply()`, `divide()`.
- Unarias: `sqrt()`, `exp()`, `log()`.

### 2.3 Inventario de álgebra lineal

- Reducciones: `sum()`, `mean()`, `variance()`, `stddev()`, `min()`, `max()`, globales y/o por eje según overload.
- Producto: `matmul()`, con vectores, matrices, lotes y broadcasting de dimensiones de lote.

No se afirma que existan todavía solve, inverse, determinant, QR, SVD, eigen, Cholesky, LU, einsum, dot, outer o tensordot. Se decidirán en A7 antes de implementarse.

## 3. Contratos transversales

### 3.1 Dtypes y promoción tensor-tensor

Solo se admiten los cuatro tipos listados. `bool`, tipos unsigned, enteros de 8/16 bits y flotantes de 16 bits están fuera del contrato actual.

| A + B | float32 | float64 | int32 | int64 |
|---|---:|---:|---:|---:|
| **float32** | float32 | float64 | float64 | float64 |
| **float64** | float64 | float64 | float64 | float64 |
| **int32** | float64 | float64 | int32 | int64 |
| **int64** | float64 | float64 | int64 | int64 |

La matriz es simétrica. Las operaciones de división con resultado promovido entero producen float64. Las operaciones unarias `sqrt`, `exp` y `log` producen float64 para entrada entera y conservan float32/float64 para entrada flotante.

### 3.2 Promoción tensor-escalar

Los escalares admitidos para esta API son exactamente los cuatro tipos RCC (los aliases estándar de C++ que correspondan a esos tipos). Se aplica promoción débil:

- Tensor flotante + escalar admitido: conserva el dtype del tensor.
- Tensor entero + escalar entero: usa el tipo común de ambos.
- Tensor entero + escalar flotante: produce float64.
- La división produce float64 si la promoción anterior es entera.

No se permiten conversiones implícitas desde bool, unsigned ni otros tipos aritméticos. Una futura ampliación debe cambiar esta tabla y sus pruebas de compilación.

### 3.3 Memoria, ownership y mutabilidad

- Un Tensor es un handle con shape, strides y offset sobre almacenamiento propio o compartido.
- Las vistas conservan la vida del almacenamiento mediante ownership compartido; no dependen de que el objeto Tensor origen siga vivo.
- La copia ordinaria de un Tensor tiene semántica shallow: comparte almacenamiento.
- Las escrituras mediante una vista o copia shallow son visibles desde los demás aliases.
- `at()` devuelve una referencia mutable en objeto mutable y referencia const en objeto const; el llamador no debe conservarla más allá de la vida del almacenamiento.
- `contiguous()` devuelve el mismo almacenamiento compartido cuando ya es contiguo y materializa almacenamiento independiente cuando necesita reordenar una vista no contigua.
- `data_ptr()` solo se ofrece para tensores contiguos; en tensor vacío devuelve nullptr.
- No hay garantía de seguridad thread-safe para escrituras concurrentes sobre aliases. Lecturas concurrentes sin escritores son permitidas únicamente mientras no exista mutación del mismo almacenamiento.
- `std::vector<T>` con su allocator estándar es el almacenamiento actual; se garantiza alineación adecuada para `T` (`alignof(T)`), no alineación SIMD sobredimensionada.
- `std::bad_alloc` se propaga desde las asignaciones estándar; no hay allocator inyectable, buffer pool ni workspace reutilizable.
- No hay operación in-place aritmética comprometida. `fill()` sí muta el storage y respeta el aliasing de vistas/copies shallow.

### 3.4 Shape, stride y vistas

- Shape usa dimensiones `size_t`; los strides se expresan en bytes mediante `ptrdiff_t`.
- El orden contiguo es row-major (C order).
- Los strides negativos se rechazan.
- Todo stride válido debe ser no negativo y múltiplo de `sizeof(T)`.
- Los strides cero no se exponen como mecanismo general de broadcast-view; no se debe construir una vista solapada por broadcasting hasta que A3/A2 fijen su seguridad.
- El offset apunta al primer elemento lógico y todo elemento direccionable debe permanecer dentro del almacenamiento.
- Las vistas de ejes, `view()` y slices comparten almacenamiento y conservan la vida del storage.
- Los layouts no vacíos deben ser no solapados; strides cero en ejes de longitud mayor que uno y combinaciones de strides solapadas se rechazan.
- Los strides negativos no están soportados. El slicing admite step estrictamente positivo; step cero y límites fuera de rango se rechazan.
- `reshape()` y `view()` exigen contigüidad y conservan el número de elementos. `view()` nunca copia.
- `flatten()` siempre materializa una copia row-major independiente. `ravel()` devuelve una vista si el tensor es contiguo y materializa una copia row-major si no lo es.
- `transpose(axes)` y `permute(axes)` usan el orden de ejes de salida y devuelven vistas; `swapaxes()` y `moveaxis()` son transformaciones de ejes sin copia.
- Los tensores escalares tienen rank 0 y un elemento; un shape con cualquier dimensión cero tiene tamaño cero.
- El producto de dimensiones debe comprobar overflow. Las formas vacías no deben desbordarse por dimensiones grandes que no generan elementos.

### 3.5 Errores y excepciones

| Condición | Excepción esperada |
|---|---|
| Shape/índices/ejes incompatibles por argumento | `std::invalid_argument` |
| Índice, eje o dirección fuera de rango | `std::out_of_range` |
| Overflow entero, de tamaño, stride u offset | `std::overflow_error` |
| Operación estadística no definida sobre entrada vacía | `std::domain_error` |
| Operación no permitida por layout/estado (p. ej. reshape no contiguo o data_ptr no contiguo) | `std::logic_error` |
| Fallo de asignación | `std::bad_alloc` propagado sin ocultarlo |

La excepción concreta debe formar parte de la prueba de cada precondición. No se aceptan resultados silenciosos, memoria inválida ni saturación implícita.

## 4. Contratos numéricos

### 4.1 Enteros

- Suma, resta y multiplicación elementwise y tensor-escalar deben comprobar overflow antes de ejecutar la operación.
- Matmul entero debe comprobar tanto cada producto como cada acumulación.
- `sum(int32/int64)` devuelve int64 y comprueba overflow en cada acumulación.
- No hay wraparound, saturación ni promoción automática a big integer.
- La división entera no se usa como salida de `divide()`; división por cero sigue las reglas flotantes tras promoción.
- La futura extensión de otras operaciones enteras debe declarar overflow, dtype de salida y excepciones antes de implementarse.

### 4.2 Flotantes y valores especiales

- Las operaciones aritméticas flotantes siguen IEEE-754 en la medida permitida por el tipo y compilador; no se habilitarán flags de fast-math que invaliden estos contratos.
- NaN se propaga en las operaciones aritméticas ordinarias.
- División por cero produce infinito con signo o NaN según IEEE-754; no lanza por defecto.
- `sqrt(x<0)` produce NaN; `log(0)` produce -Inf; `log(x<0)` produce NaN.
- No se reemplazan silenciosamente NaN/Inf por valores finitos.
- El orden de reducción flotante puede afectar el último bit; no se promete igualdad bit a bit entre kernels o plataformas.

### 4.3 Reducciones

- `sum` de flotantes conserva dtype; `sum` de enteros produce int64.
- `mean`, `variance` y `stddev` producen float64 para entrada entera y conservan dtype para entrada flotante.
- `variance` usa varianza poblacional (ddof=0).
- Las reducciones estadísticas sobre conjunto/slice vacío lanzan `std::domain_error`; sum de vacío produce cero.
- La media propaga NaN; +Inf y -Inf juntos producen NaN; una sola polaridad infinita domina.
- Varianza y desviación estándar con cualquier entrada no finita producen NaN según contrato numérico actual.
- `min/max` sobre vacío lanzan `std::domain_error`. La semántica de NaN para min/max debe quedar explícitamente probada antes de su aceptación final.

### 4.4 Tolerancias de aceptación

Las pruebas deben separar exactitud matemática de tolerancia de representación:

- Enteros, shapes, strides, índices, errores y clasificación de valores especiales: comparación exacta.
- Flotantes elementwise: comparación con `abs(error) <= atol + rtol * abs(reference)`, y comprobación separada de NaN, signo de infinitos y signo de cero cuando sea relevante.
- Presupuesto inicial de regresión: float32 `atol=1e-6, rtol=1e-5`; float64 `atol=1e-12, rtol=1e-10`.
- Reducciones y matmul deben tener pruebas de tamaños y condicionamiento variados; si una referencia independiente demuestra que el presupuesto no es adecuado para un caso concreto, la prueba debe declarar una tolerancia específica justificada, no ampliar globalmente el margen.
- Los presupuestos anteriores son criterios de prueba, no promesas de error máximo para toda entrada ni garantía de reproducibilidad bit a bit.

## 5. Contrato de álgebra lineal

- `matmul` acepta operandos de rank >= 1 y rechaza escalares.
- Compatibilidad exige igualdad de las dimensiones de contracción.
- Los lotes se combinan mediante broadcasting de las dimensiones iniciales.
- Vector-vector produce escalar; vector-matriz y matriz-vector eliminan la dimensión artificial correspondiente; matriz-matriz conserva las dos dimensiones finales.
- Dtype de salida usa la matriz tensor-tensor.
- Los enteros comprueban overflow en producto y acumulación.
- El kernel de referencia portable es la autoridad semántica; cualquier kernel optimizado debe coincidir dentro de las tolerancias definidas.
- Los algoritmos avanzados (solve, factorizaciones, SVD/eigen, inverse, etc.) requieren contratos independientes en A7; no forman parte de la API actual.

## 6. Concurrencia y rendimiento

- La implementación base debe ser correcta y portable en C++17 sin requerir SIMD ni threads.
- La optimización no puede cambiar dtype, shape, excepciones, aliasing ni semántica de valores especiales.
- Las escrituras concurrentes sobre el mismo storage no están soportadas salvo que una API futura declare sincronización explícita.
- Las reducciones paralelas deben declarar si el orden de acumulación cambia; se validan numéricamente contra la ruta secuencial.
- Ninguna mejora de rendimiento se acepta sin benchmark reproducible, baseline y verificación de corrección.

## 7. Trazabilidad requisito → implementación → prueba

| ID | Requisito | Implementación principal | Prueba/validación existente o requerida |
|---|---|---|---|
| CORE-DTYPE-01 | Solo cuatro dtypes | `tensor.hpp` | `test_dtype_promotion.cpp`, `test_scalar_promotion.cpp`, pruebas negativas de compilación requeridas |
| CORE-DTYPE-02 | Matriz de promoción | `operations.hpp` | `test_dtype_promotion.cpp`, `test_scalar_promotion.cpp`; completar 16 pares |
| CORE-MEM-01 | Ownership compartido y vida de vistas | `tensor.hpp` | `test_tensor.cpp`, pruebas de destrucción del origen y aliases requeridas |
| CORE-LAYOUT-01 | Shape/stride/offset válidos | `tensor.hpp` | `test_tensor.cpp`, `test_core_boundaries.cpp`, fuzzing requerido |
| CORE-VIEW-01 | Vistas, layout no solapado y mutación compartida | `tensor.hpp` | `test_tensor.cpp`, `test_shape_manipulation.cpp`, `test_axis_manipulation.cpp`; composición y casos límite A3 añadidos |
| CORE-OPS-01 | Broadcasting y elementwise | `operations.hpp` | `test_operations.cpp`, suites de promoción; diferencial requerido |
| CORE-OVERFLOW-01 | Overflow entero comprobado | `operations.hpp`, `linalg.hpp` | `test_integer_overflow.cpp`, `test_integer_reductions.cpp`, UBSan requerido |
| CORE-CONVERT-01 | astype checked | `tensor.hpp` | `test_dtype_conversion.cpp`; matriz completa de extremos requerida |
| CORE-REDUCE-01 | Reducciones y semántica de vacío/NaN/Inf | `linalg.hpp` | `test_linalg.cpp`, `test_integer_reductions.cpp`; diferencial ampliado requerido |
| CORE-MATMUL-01 | Matmul vector/matriz/batched | `linalg.hpp` | `test_linalg.cpp`; oráculo independiente y fuzzing requeridos |
| CORE-ERROR-01 | Excepciones deterministas | Todos los headers Core | pruebas negativas por API requeridas |
| CORE-PERF-01 | Kernel optimizado equivalente | kernels Core | `benchmark_matmul.cpp` inicial; baseline multioperación requerido |

Las celdas de pruebas requeridas no se consideran cubiertas hasta que el código de prueba exista y se ejecute con resultado satisfactorio.

## 8. Exclusiones explícitas y decisiones pendientes

Fuera del contrato actual: bool/unsigned/float16/bfloat16; strides negativos; broadcast views y cualquier vista solapada; indexación por máscaras/índices avanzados; gather/scatter/take; concatenación/stack/split/chunk/repeat; `broadcast_to`; operaciones in-place aritméticas; allocator configurable; GPU; BLAS/LAPACK como dependencia obligatoria; operaciones avanzadas de factorización; compatibilidad completa NumPy/PyTorch. Estas APIs no son necesarias para cerrar A3 porque no pertenecen a la superficie comprometida de A1; su incorporación exige ampliar primero el contrato y añadir suites específicas.

Estas exclusiones no impiden ampliar RCC. Evitan que una función se considere prometida o terminada sin diseño, implementación y aceptación propios. Las decisiones para añadir o retirar elementos deben registrarse aquí y actualizar la matriz de pruebas antes del código.

## 9. Condiciones de cierre de A1

- [x] Frontera entre Core y capas consumidoras definida.
- [x] Headers públicos del Core identificados e inventario inicial de APIs documentado.
- [x] Dtypes y matriz tensor-tensor definidos.
- [x] Promoción tensor-escalar definida.
- [x] Ownership, aliasing, mutabilidad y concurrencia definidos.
- [x] Shape, stride, vistas y layout definidos.
- [x] Política de excepciones definida.
- [x] Semántica de enteros, IEEE-754 y reducciones definida.
- [x] Tolerancias de prueba iniciales definidas.
- [x] Trazabilidad requisito → implementación → pruebas registrada.
- [ ] Implementación conforme a todos los contratos (A2–A8).
- [ ] Ejecución completa de pruebas y CI sobre el HEAD final (A9).

**A1 queda cerrado como especificación. RCC Core no queda terminado ni aceptado por cerrar A1.**


## 10. Cierre de A3 — Tensor, formas y vistas

A3 implementa y prueba la superficie de Tensor comprometida en el inventario de A1. No incluye indexación avanzada, gather/scatter, concatenación ni broadcast views, que permanecen explícitamente fuera del contrato.

- Layout no vacío validado: strides alineados, no negativos, dentro del storage y sin solapamiento entre ejes.
- Strides negativos y vistas solapadas rechazados por contrato.
- `reshape()` y `view()` comparten storage y exigen contigüidad.
- `flatten()` materializa siempre; `ravel()` conserva vista cuando es contiguo y copia cuando no.
- `transpose()`, `permute()`, `swapaxes()` y `moveaxis()` devuelven vistas.
- `expand_dims()` y `squeeze()` conservan aliasing.
- `slice()` admite step positivo, comprueba límites y overflow y preserva vistas anidadas.
- Los casos escalares, vacíos, no contiguos y composición de vistas tienen pruebas de regresión.

El código y las pruebas de A3 están implementados en la rama de desarrollo. La aceptación final depende de compilar y ejecutar las suites en CI y en el entorno local del usuario; no se declara validación de ejecución por la mera presencia de los tests.
