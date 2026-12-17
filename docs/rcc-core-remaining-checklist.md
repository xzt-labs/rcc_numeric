# RCC Core — Lista operativa de cierre

Esta lista amplía la hoja de ruta general con los trabajos necesarios para poder declarar **RCC Core terminado y listo para validación local**. No confundir tareas documentadas con tareas implementadas o validadas.

## 1. Auditoría, arquitectura y contratos

- [x] Delimitar RCC Core frente a las capas consumidoras.
- [x] Inventariar los headers públicos y las APIs actuales de Tensor, operaciones y álgebra lineal.
- [x] Definir los contratos transversales de entradas, salidas, layout y errores.
- [x] Definir propiedad, vida útil, aliasing, mutabilidad y concurrencia.
- [x] Definir matriz completa de promoción entre los cuatro dtypes admitidos.
- [x] Definir promoción tensor-escalar y reglas de salida para división/unarias.
- [x] Definir semántica numérica, valores especiales y tolerancias iniciales de prueba.
- [x] Crear trazabilidad requisito → implementación → prueba/validación.
- [x] Registrar explícitamente APIs actuales, exclusiones y decisiones que requieren ampliación de alcance.

**Especificación A1:** `docs/rcc-core-api-contracts.md`. El cierre de A1 es documental; la conformidad de código y la ejecución de pruebas siguen pendientes en A2–A9.

## 2. Memoria y almacenamiento

- [x] Auditar el modelo actual de ciclo de vida: shared ownership sobre `std::vector<T>`.
- [x] Validar límites de tamaño direccionable, offset y span físico con aritmética comprobada; A3 añade cobertura de composiciones permute/slice/materialización. La capacidad permanece encapsulada y no se expone ni modifica después de construir el storage.
- [x] Definir alineación garantizada: `alignof(T)`; no se promete alineación SIMD.
- [x] Definir asignador CPU: allocator estándar de `std::vector`; `std::bad_alloc` se propaga.
- [x] Evaluar buffers/workspace: no introducir pool/reutilización hasta que benchmarks demuestren necesidad.
- [x] Probar vistas que sobreviven al Tensor de origen.
- [x] Probar copias superficiales y profundas mediante shallow copy y `Tensor::clone()`.
- [x] Definir aliasing de mutación: no hay aritmética in-place; `fill()` muta aliases compartidos y está probado.
- [x] Decidir estrategia de allocation failure: conservar allocator estándar, propagar `std::bad_alloc` y no introducir allocator inyectable artificial; el fallo de asignación del sistema no se simula en unit tests.
- [x] Decidir que no se requieren contadores de memoria en esta etapa.
- [ ] Ejecutar las nuevas pruebas y ASan/UBSan sobre el HEAD actual (runner CI actual no inicia pasos; validación local aún pendiente).

**Informe A2:** `docs/rcc-core-memory-audit.md`. Implementación y cobertura de ownership ampliadas; A2 permanece abierto únicamente por validación de ejecución GCC/Clang y ASan/UBSan con logs verificables.

## 3. Tensor, formas y vistas

- [x] Auditar todas las operaciones de shape y stride de la API comprometida.
- [x] Validar offsets y spans para vistas no contiguas con aritmética comprobada.
- [x] Definir y aplicar rechazo explícito de strides negativos.
- [x] Definir y aplicar rechazo de strides cero en ejes no unitarios y de layouts solapados.
- [x] Completar y añadir pruebas para reshape, flatten, ravel y view.
- [x] Completar y añadir pruebas para transpose, permute, swapaxes y moveaxis.
- [x] Completar y añadir pruebas para squeeze y expand_dims.
- [x] Completar y añadir pruebas para slicing con step positivo, límites y overflow.
- [x] Definir el alcance: indexación por máscaras e índices avanzados quedan fuera de la API A1.
- [x] Gather, scatter y take quedan fuera del contrato A1; no son requisitos de cierre A3.
- [x] Concat, stack, split, chunk y repeat quedan fuera del contrato A1; no son requisitos de cierre A3.
- [x] broadcast_to y expand como broadcast views quedan fuera del contrato A1 para evitar aliasing solapado.
- [x] Añadir pruebas de composición de vistas, aliasing y materialización.
- [x] Añadir pruebas de tensores escalares, vacíos y límites de dimensiones.
- [ ] Ejecutar suites A3, ASan y UBSan en CI y en el entorno local autorizado.

**Informe A3:** `docs/rcc-core-a3-tensor-shapes-views.md`. Implementación y pruebas añadidas; aceptación de ejecución pendiente.

## 4. Dtypes, promoción y conversión

- [x] Restringir el soporte actual a float32, float64, int32 e int64.
- [x] Añadir conversiones explícitas checked mediante astype para los dtypes actuales.
- [ ] Probar exhaustivamente las 16 combinaciones de promoción tensor-tensor.
- [ ] Probar promociones tensor-escalar para cada dtype y tipo escalar aceptado.
- [ ] Documentar la precisión perdida en conversiones integer-to-float.
- [ ] Validar conversiones en límites exactos, subnormales, NaN, +Inf y -Inf.
- [ ] Decidir si bool, int8, uint8, int16, float16 y bfloat16 entran en el alcance del Core inicial.
- [ ] Definir endianness y representación estable para serialización.

## 5. Operaciones matemáticas

- [ ] Inventariar operaciones existentes y contrastarlas con contratos documentados.
- [ ] Completar operaciones faltantes comprometidas: división, potencia, negación, abs, clamp y comparaciones.
- [ ] Completar funciones trascendentales requeridas por el alcance: exp/log/sqrt/sin/cos/erf.
- [ ] Completar min/max elementwise y reductions.
- [ ] Completar where/maximum/minimum.
- [ ] Completar prod, cumsum, cumprod y logsumexp si se mantienen en el alcance.
- [ ] Completar softmax y log_softmax en Core o dejar contrato explícito en el módulo NN.
- [ ] Definir y probar división por cero y valores especiales.
- [ ] Probar broadcasting para todas las familias de operaciones.
- [ ] Revisar overflow/underflow y estabilidad numérica en todas las reducciones.

## 6. Seguridad numérica y errores

- [x] Comprobar overflow en suma, resta y producto enteros elementwise/escalar.
- [x] Comprobar overflow entero en matmul.
- [x] Comprobar overflow de sumas enteras acumuladas.
- [x] Comprobar límites de tamaño del almacenamiento e índices lineales.
- [x] Rechazar conversiones explícitas fuera de rango y float no finito a entero.
- [ ] Auditar overflow en todas las operaciones restantes, reducciones, índices, strides y offsets.
- [ ] Auditar división entera, división por cero y operaciones mixtas.
- [ ] Definir jerarquía consistente de excepciones y mensajes.
- [ ] Comprobar que no se filtran excepciones inesperadas ni comportamiento indefinido.
- [ ] Añadir pruebas de ±0, subnormales, NaN, ±Inf y valores límite.
- [ ] Definir y probar garantías de seguridad ante allocation failure.

## 7. Álgebra lineal

- [ ] Auditar matmul vectorial, matricial y batched en layouts contiguos/no contiguos.
- [ ] Completar dot, outer y tensordot.
- [ ] Añadir gemm/batched gemm optimizados y compararlos con ruta de referencia.
- [ ] Implementar y probar LU.
- [ ] Implementar y probar QR.
- [ ] Implementar y probar Cholesky.
- [ ] Implementar y probar solve y least squares.
- [ ] Implementar SVD y eigenvalores/eigenvectores si se mantienen en el alcance inicial.
- [ ] Implementar inverse/determinant y normas/condicionamiento si se mantienen en el alcance inicial.
- [ ] Comparar resultados con BLAS/LAPACK u oráculo independiente y tolerancias documentadas.
- [ ] Definir backend externo opcional y su política de compatibilidad.

## 8. Rendimiento CPU

- [ ] Establecer benchmarks base reproducibles antes de optimizar.
- [ ] Conservar kernels escalares/portables como referencia.
- [ ] Diseñar despacho por capacidades de CPU.
- [ ] Implementar SIMD por plataforma con fallback portable.
- [ ] Implementar matmul bloqueado y optimización de caché.
- [ ] Diseñar pool de hilos configurable.
- [ ] Paralelizar operaciones grandes con umbrales medidos.
- [ ] Controlar oversubscription y evitar data races/false sharing.
- [ ] Definir reproducibilidad de reducciones paralelas.
- [ ] Medir throughput, latencia y escalabilidad en varios tamaños.
- [ ] Aceptar cada optimización solo si conserva precisión y mejora medida.

## 9. Pruebas y validación

- [ ] Ejecutar todas las suites en GCC con warnings-as-errors.
- [ ] Ejecutar todas las suites en Clang.
- [ ] Ejecutar ASan y UBSan en todas las suites aplicables.
- [ ] Ejecutar TSan cuando exista código concurrente.
- [ ] Ejecutar fuzzing determinista de shapes, strides, índices y broadcasting.
- [ ] Añadir pruebas diferenciales contra una referencia independiente.
- [ ] Cubrir cada dtype, operación, layout y caso de error.
- [ ] Probar headers autocontenidos.
- [ ] Probar instalación y consumo del paquete CMake.
- [ ] Probar compilación desde un proyecto consumidor limpio.
- [ ] Conseguir CI verde con logs y pasos verificables en el HEAD final.
- [ ] Ejecutar benchmarks y registrar hardware, compilador y configuración.

## 10. Documentación y aceptación

- [ ] Documentar API pública, dtypes, promociones, errores y tolerancias.
- [ ] Documentar limitaciones conocidas y operaciones no soportadas.
- [ ] Añadir ejemplos mínimos reproducibles.
- [ ] Revisar consistencia entre README, contratos y código.
- [ ] Revisar compatibilidad API/ABI y versionado.
- [ ] Completar revisión de seguridad de memoria y concurrencia.
- [ ] Confirmar que todos los criterios de aceptación tienen pruebas trazables.
- [ ] Declarar RCC Core terminado solo con CI verde y evidencias de validación.
- [ ] Entregar comandos de prueba local y dejar la aceptación final al usuario.

## Estado actual

Las casillas marcadas reflejan cambios presentes en la rama de desarrollo, no validación independiente. No se marca como terminado el Core: todavía faltan cobertura diferencial/fuzzing, SIMD y paralelismo, benchmarks y una ejecución CI verificable. La aceptación local queda pendiente de ejecución por el usuario.
