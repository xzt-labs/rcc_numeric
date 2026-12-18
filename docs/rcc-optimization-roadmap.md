# RCC — plan de arquitectura y optimización integral

**Estado:** plan de trabajo activo; no es una declaración de optimización completada.
**Rama de trabajo:** `architecture/optimized-core-roadmap-2026-12-18`
**Baseline:** `docs/rcc-layout-baseline-2026-12-18.md`
**Diseño relacionado:** `docs/rcc-tensor-iterator-design.md`

## Objetivo

Construir un núcleo numérico rápido, predecible y correcto. Reducir trabajo redundante, asignaciones, accesos indirectos y movimientos de datos. Gestionar memoria con ownership y lifetime explícitos, sin introducir copias, aliasing, concurrencia o políticas de caché que cambien resultados de forma silenciosa.

La optimización se acepta únicamente cuando supera pruebas de corrección y demuestra una mejora medible frente al baseline bajo condiciones reproducibles.

## Principios no negociables

1. Corrección antes que velocidad: API, shapes, broadcasting, dtypes, aliasing, excepciones, overflow e IEEE-754 se preservan.
2. Medir antes y después: benchmark por operación, dtype, shape y layout; separar latencia, throughput y asignaciones.
3. No optimizar a ciegas: perfilar para distinguir CPU, memoria, allocator, cache misses y overhead de abstracción.
4. Fast paths explícitos: rutas contiguas, layouts regulares y casos especiales seleccionados durante la preparación; fallback general correcto.
5. Preparar una vez, ejecutar muchas: validar shapes/strides y calcular offsets antes del bucle; no construir índices ni validar cada elemento.
6. Memoria explícita: no introducir pools, cachés ni reutilización de buffers hasta tener reglas de ownership, lifetime, aliasing y sincronización verificables.
7. Portabilidad C++17: ninguna dependencia obligatoria de AVX2 ni flags que relajen semántica IEEE. SIMD y paralelismo serán capas opcionales posteriores.
8. Cambios pequeños y reversibles: una fase, una responsabilidad y criterios de aceptación claros.

## Arquitectura objetivo

### A. Tensor y layout

- `Storage<T>`: propiedad y acceso al buffer físico; primera versión conserva `std::vector<T>`.
- `TensorLayout`: shape, strides en bytes y offset en elementos, con validación centralizada.
- `Tensor<T>`: handle/API pública que combina storage compartido y layout.
- Las vistas siguen compartiendo storage; `clone()` sigue copiando; `contiguous()` conserva aliasing si ya es contiguo.
- No se permiten strides negativos, layouts solapados ni broadcast views públicas en esta migración.

### B. Motor de iteración

- `IterationPlan<N>`: plan efímero no propietario; rank dinámico y cantidad de operandos estática.
- Strides efectivos en elementos, incluyendo stride cero interno para broadcasting.
- Validación y conversión de strides una vez por operación.
- Ruta contigua por punteros; ruta general mediante odómetro y offsets incrementales.
- Compactación de dimensiones solo cuando es válida para todos los operandos.
- Sin `unravel_index`, `broadcast_index`, `Tensor::at` ni vectores temporales dentro del loop de elementos.
- Inner-run/block path solo si el benchmark muestra que la ruta general lo necesita.

### C. Kernels numéricos

- Kernels elementwise desacoplados del cálculo de layout.
- Mantener fast paths contiguos existentes si siguen siendo más rápidos.
- Broadcasting y vistas no contiguas migran al plan común.
- Reducciones tendrán planes propios que preserven acumuladores estables.
- Matmul tendrá planificación y kernels matriciales especializados; no se forzará dentro del iterador elementwise.
- Autograd y NN migran después de estabilizar el núcleo.

### D. Gestión de memoria

Orden de trabajo:

1. Medir asignaciones y bytes temporales por operación; establecer contadores o benchmarks de asignación sin contaminar tiempos de kernel.
2. Eliminar allocations por elemento y temporales innecesarios mediante planes reutilizables durante una operación.
3. Medir materializaciones y copias; evitar copias cuando el contrato permite vistas, pero nunca cambiar semántica de aliasing.
4. Evaluar buffer/workspace reutilizable con lifetime acotado y opt-in.
5. Evaluar allocator/pool/alineación solo si perfiles muestran que allocator o alineación son cuellos de botella.
6. Si se añade reutilización concurrente, definir ownership, sincronización, thread-safety, excepciones y liberación determinista antes de habilitarla.

No se introducirá un pool global ni caché implícita como primera solución. La reutilización prematura puede aumentar RAM retenida, fragmentación, riesgos de aliasing y complejidad de concurrencia.

### E. Backend y paralelismo

- Primera meta: excelente rendimiento single-thread y portable.
- Compilador optimiza loops simples; revisar vectorización con reportes/assembly.
- SIMD explícito opcional solo después de medir, con fallback portable y tests equivalentes.
- Paralelismo solo con umbrales de tamaño medidos; evitar overhead en tensores pequeños y oversubscription.
- No usar globalmente `-ffast-math` ni `-fno-math-errno`.

## Fases y puertas de aceptación

### Fase 0 — Baseline (registrado; requiere mejorar reproducibilidad)

- [x] Benchmark inicial de broadcasting, transposed unary y scalar.
- [x] Casos adicionales para dos vistas transpuestas y slices stepped.
- [x] Registrar salida observada en `docs/rcc-layout-baseline-2026-12-18.md`.
- [ ] Registrar versiones de compilador, Python, NumPy, flags, CPU y estado de carga.
- [ ] Ejecutar varias sesiones independientes y guardar dispersión, no solo una mediana.

### Fase 1 — Storage y TensorLayout

- Separar responsabilidades sin cambiar API pública.
- Centralizar invariantes de layout y conversiones seguras bytes/elementos.
- Migrar constructores, vistas, acceso, clone y contiguous.
- No cambiar kernels en esta fase.

Aceptación: suite completa, pruebas de aliasing/lifetime/empty/overflow, ASan y UBSan; comparación de API/contratos y benchmark sin regresiones relevantes.

### Fase 2 — IterationPlan

- Implementar y probar plan independiente de operaciones.
- Cubrir rank 0/1, empty, dims=1, broadcasting, offset, transpose, stepped slices, layouts mixtos, overflow y shape inválido.
- Añadir pruebas de offsets calculados contra un oráculo independiente.

Aceptación: pruebas unitarias del plan, sanitizadores y cero allocations por elemento. Medir el coste de preparar el plan por separado.

### Fase 3 — Migración elementwise

Orden inicial:
1. binary broadcasting;
2. unary sobre vistas no contiguas;
3. scalar y binary contiguos, solo si no pierden frente a fast paths;
4. astype y materialización de vistas.

Aceptación: comparación diferencial completa, IEEE-754, enteros/overflow, excepciones, sanitizadores y benchmark antes/después en todos los layouts representativos.

### Fase 4 — Memoria y materialización

- Instrumentar allocations, bytes y copias.
- Reducir temporales observados en perfiles.
- Diseñar workspace/pool únicamente con evidencia.
- Pruebas de lifetime, aliasing, excepción, concurrencia y retención de memoria.

Aceptación: mejora medida de latencia o memoria sin crecimiento descontrolado de RSS ni cambios de contrato.

### Fase 5 — Reducciones y álgebra lineal

- Planes especializados para sum/mean/variance/stddev/min/max.
- Preservar estabilidad numérica.
- Matmul: baseline separado, blocking/packing solo medidos y fallback portable.
- No mezclar mejoras de matmul con cambios elementwise.

Aceptación: precisión comparada contra oráculos, casos extremos y benchmarks por tamaños/dtypes.

### Fase 6 — Autograd y NN

- Medir overhead de nodos, gradientes y temporales.
- Evaluar gradientes diferidos solo como cambio separado.
- Reutilizar el motor de iteración donde sea semánticamente adecuado.
- Mantener kernels especializados para softmax, normalización y atención.

### Fase 7 — SIMD y paralelismo

- Inspeccionar vectorización real y límites de ancho de banda.
- Añadir kernels SIMD por arquitectura solo con fallback y pruebas.
- Añadir paralelismo con umbrales calibrados y control de threads.
- Medir rendimiento y consumo de memoria en hardware de referencia y adicional.

## Matriz de calidad

Cada fase debe cubrir:

- Correctitud: shapes, dtype, valores, excepciones, broadcasting, aliasing y lifetime.
- Numérica: NaN, Inf, ±0, subnormales, overflow/underflow y precisión acumulada.
- Seguridad de memoria: ASan, UBSan y pruebas de límites.
- Rendimiento: medianas y dispersión, múltiples tamaños y layouts, warmup controlado.
- Memoria: allocations/operación, bytes temporales, copias y RSS en pruebas prolongadas.
- Portabilidad: build portable C++17 sin requerir ISA específica.
- Regresión: ningún cambio se acepta por una mejora aislada si degrada sustancialmente otros casos sin justificación.

## Primer trabajo autorizado

Comenzar por Fase 1 en una rama independiente basada en el baseline actual. Inspeccionar todos los usos de los miembros internos de `Tensor<T>` antes de editar. Diseñar una migración que no exponga Storage ni TensorLayout como API pública y que no cambie semántica. Añadir pruebas antes de mover responsabilidades.

No implementar todavía pools, allocator propio, SIMD explícito, paralelismo ni cambios de precisión.
