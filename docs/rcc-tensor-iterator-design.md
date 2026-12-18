# RCC Core — diseño de almacenamiento e iteración de tensores

**Estado:** propuesta de arquitectura; no implementada.
**Base auditada:** `perf/contiguous-elementwise-kernels-2026-12-18` en `befe8a882cf9da00273bc1ceea290b35a28cf762`.
**Objetivo:** reducir trabajo repetido en operaciones numéricas sin cambiar la API pública ni los contratos de Tensor.

## 1. Decisión de arquitectura

La primera refactorización debe introducir dos conceptos internos separados:

1. **Storage:** propietario de la memoria y responsable de su vida útil.
2. **TensorLayout:** descripción de la vista lógica: shape, strides en bytes y offset en elementos.
3. **IterationPlan / TensorIterator:** plan preparado una vez para recorrer una o varias vistas y escribir una salida row-major.

La API pública `Tensor<T>` permanece como handle que combina almacenamiento compartido y layout. No se exige que los nuevos tipos internos sean públicos.

No se cambia todavía el allocator, el formato de almacenamiento físico, la API de vistas, los dtypes ni el backend de ejecución.

## 2. Modelo de almacenamiento

### 2.1 Estado actual

`Tensor<T>` mantiene:

- `shared_ptr<vector<T>> storage_`;
- `vector<size_t> shape_`;
- `vector<ptrdiff_t> strides_`, expresados en bytes;
- `ptrdiff_t offset_`, expresado en elementos.

La copia ordinaria es shallow. Las vistas comparten storage. `clone()` siempre materializa; `contiguous()` materializa solamente si hace falta. Las escrituras a través de aliases son visibles entre ellos.

### 2.2 Diseño propuesto

Introducir un tipo interno `Storage<T>` que encapsule el buffer y su propiedad. La primera implementación conservará `std::vector<T>` como mecanismo físico:

- `data()`, `size()` y acceso al buffer;
- ownership compartido por `shared_ptr<Storage<T>>`;
- sin API pública de allocator;
- sin pool ni reutilización implícita;
- sin promesa de alineación mayor que la requerida por `T`.

Agrupar shape, strides y offset en un `TensorLayout` interno. Los strides seguirán expresándose en bytes para no cambiar el contrato existente; el offset seguirá expresándose en elementos.

Este paso separa responsabilidades y crea un punto único para futuras políticas de memoria, pero **no se presenta como una optimización de asignaciones**. El número y coste de asignaciones se medirá por separado antes de diseñar un buffer allocator propio.

### 2.3 Invariantes obligatorios

- Un Tensor y sus vistas mantienen vivo el storage compartido.
- Copia ordinaria y vistas conservan aliasing.
- `clone()` siempre produce storage independiente.
- `contiguous()` conserva aliasing cuando ya es contiguo.
- `data_ptr()` público continúa exigiendo layout contiguo y devuelve `nullptr` para un tensor vacío.
- Strides negativos y layouts solapados siguen rechazados.
- No se introducen broadcast views públicas ni strides cero en layouts de Tensor.
- La validación de offsets y límites debe seguir detectando overflow antes de acceder a memoria.
- Los tensores vacíos no deben formar punteros ni offsets direccionables fuera del storage.

## 3. Plan de iteración común

### 3.1 Responsabilidad

El iterador no es un nuevo Tensor ni un nuevo tipo de vista. Es un plan efímero creado por una operación para describir cómo leer uno o varios operandos y escribir el resultado.

El plan recibe:

- shape de salida ya validado mediante broadcasting;
- offset inicial de cada operando;
- strides de cada operando alineados con el rank de salida;
- tamaño total de salida;
- strides de salida row-major.

Los strides del plan se normalizan a **elementos**, no bytes. La conversión desde los strides en bytes del Tensor se realiza durante la preparación y se valida una sola vez.

### 3.2 Broadcasting sin crear vistas

Para alinear un operando con el rank de salida:

- se añaden dimensiones líderes virtuales de tamaño uno;
- una dimensión de entrada igual a uno que se expande recibe stride efectivo cero;
- una dimensión igual a la de salida conserva su stride físico;
- las dimensiones incompatibles se rechazan antes de ejecutar el kernel.

El stride cero existe únicamente en los metadatos internos del plan. No se materializa un Tensor con stride cero y no se altera la regla actual que rechaza vistas solapadas.

Ejemplos:

| Operación | Strides efectivos del operando |
|---|---|
| `[M,N] + [N]` | entrada fila: `[0, stride_N]` |
| `[M,1] + [1,N]` | primer operando: `[stride_M, 0]`; segundo: `[0, stride_N]` |
| `[M,N] + escalar` | escalar conceptual: todos los strides cero |
| Igual shape con una vista transpuesta | conserva los strides físicos permutados |

### 3.3 Representación interna recomendada

Usar un plan con rank dinámico y cantidad de operandos estática por instanciación:

- `IterationPlan<N>` almacena shape/dimensiones compactadas y `std::array<OperandIteration, N>`;
- cada `OperandIteration` contiene offset inicial y strides efectivos en elementos;
- las operaciones binarias usan `N=2`, unarias y conversiones `N=1`;
- la salida siempre es row-major y su posición se deriva del índice lineal;
- el plan no es propietario de los Tensores; los operandos permanecen vivos durante el kernel.

La cantidad de operandos es pequeña y conocida en compilación; el rank permanece dinámico. Así evitamos `std::function`, vectores temporales por elemento y despacho virtual dentro del bucle.

### 3.4 Recorrido genérico

El recorrido general mantiene coordenadas y offsets incrementales:

1. Inicializar coordenadas y offsets una vez.
2. Ejecutar el kernel para las posiciones actuales.
3. Incrementar el eje interior.
4. Al terminar una dimensión, retroceder el desplazamiento de esa dimensión y avanzar el eje exterior.
5. Terminar al alcanzar el número de elementos.

No se llama a `unravel_index()`, `broadcast_index()` ni `Tensor::at()` por elemento. La validación de shape, strides y límites ocurre al construir el plan.

El estado de coordenadas y offsets se reserva una sola vez por plan. No se crean vectores dentro del bucle de elementos.

### 3.5 Compactación de dimensiones

Durante la preparación se pueden fusionar dimensiones adyacentes cuando la relación de strides permite preservar exactamente el orden lógico para **todos** los operandos.

Para dos dimensiones contiguas `outer, inner`, la fusión es válida para un operando cuando:

- su stride exterior equivale al stride interior multiplicado por el tamaño interior; o
- ambos strides son cero por broadcasting; o
- una de las dimensiones tiene tamaño uno y su stride no afecta al direccionamiento.

La fusión solo se aplica si la condición se cumple para todos los operandos. Si hay duda, se mantienen las dimensiones originales. La compactación es una optimización del plan, no un requisito de corrección.

### 3.6 Rutas de ejecución

El diseño contempla tres rutas, seleccionadas durante la preparación:

1. **Contigua:** todos los operandos tienen recorrido lineal compatible; usar punteros y bucle lineal.
2. **Inner-run:** existe un sufijo de dimensiones que permite recorrer bloques interiores con incrementos simples; iterar bloques y actualizar offsets exteriores entre bloques.
3. **General:** odómetro multidimensional con offsets incrementales.

La primera implementación puede entregar la ruta contigua y la general. La ruta inner-run se añadirá solo si los benchmarks muestran que la ruta general no es suficiente.

No se introducen instrucciones SIMD explícitas ni flags de fast-math en esta etapa. El compilador podrá vectorizar los bucles compatibles sin cambiar contratos IEEE-754.

## 4. Frontera de responsabilidades

| Componente | Responsabilidad | No debe hacer |
|---|---|---|
| `Storage<T>` | propiedad, tamaño y acceso al buffer | conocer broadcasting o shape |
| `TensorLayout` | shape, strides, offset y validación de layout | ejecutar operaciones numéricas |
| `Tensor<T>` | API pública, vistas, aliasing y conversiones | reconstruir índices en kernels |
| `IterationPlan<N>` | alinear operandos, validar y preparar recorridos | poseer storage o realizar aritmética de la operación |
| Kernel | ejecutar una operación sobre offsets/punteros ya preparados | recalcular broadcasting o validar índices por elemento |
| Reducción | planificar e iterar salida y eje reducido | forzar semántica de reducción dentro del iterador elementwise |
| Matmul | planificar lotes y bloques matriciales | convertirse en una reducción elementwise genérica |

## 5. Qué reutiliza el iterador y qué no

### Debe reutilizarlo

- operaciones binarias con broadcasting;
- operaciones escalares;
- operaciones unarias;
- conversiones `astype`;
- copia/materialización de vistas;
- acumulación y transformaciones elementwise de gradientes.

### Debe tener planes especializados

- `sum`, `mean`, `variance`, `stddev`, `min`, `max`: requieren un plan de reducción con eje exterior/interior y acumulador numérico apropiado;
- `matmul`: requiere un plan de lote y un kernel matricial, con espacio para blocking;
- atención, softmax y normalización: pueden reutilizar recorridos elementwise cuando proceda, pero conservan kernels especializados para reducciones y patrones de memoria.

No se debe forzar una abstracción universal que empeore matmul o las reducciones.

## 6. Compatibilidad y contratos preservados

La implementación debe mantener sin cambios:

- C++17;
- API pública y firmas actuales de Tensor y operaciones;
- dtypes admitidos y reglas de promoción;
- broadcasting NumPy-like existente;
- ownership compartido, aliasing y mutabilidad;
- orden row-major de materializaciones;
- reglas de strides, vistas, reshape, clone y contiguous;
- comprobación de overflow entero;
- comportamiento IEEE-754 y clasificación de NaN/Inf/±0;
- excepciones definidas por los contratos;
- resultados y tolerancias de reducciones y matmul.

No se activa `-ffast-math` ni `-fno-math-errno` globalmente. Cualquier futura optimización que altere errno debe ser una decisión explícita y localizada.

## 7. Secuencia de migración

### ITER-0 — Baseline y contrato

- Congelar el HEAD base y registrar benchmarks actuales.
- Añadir casos diferenciales de broadcasting y layouts que faltan.
- Registrar asignaciones/costes cuando exista un mecanismo reproducible.
- No cambiar implementación.

**Aceptación:** pruebas existentes y nuevas ejecutables; resultados de referencia guardados.

### ITER-1 — Storage y TensorLayout internos

- Introducir `Storage<T>` y `TensorLayout` internos.
- Migrar constructores, vistas, acceso, clone y contiguous sin cambiar semántica.
- Mantener `Tensor<T>` como API pública.
- No cambiar todavía kernels.

**Aceptación:** toda la suite Tensor, pruebas generadas de vistas y ASan/UBSan; pruebas de aliasing y lifetime.

### ITER-2 — IterationPlan

- Implementar preparación de operandos y broadcasting efectivo.
- Implementar ruta contigua y recorrido general sin asignaciones por elemento.
- Añadir compactación conservadora de dimensiones.
- No cambiar todavía todas las operaciones.

**Aceptación:** pruebas unitarias del plan para rank 0, dimensiones vacías, ejes de tamaño uno, broadcasting y vistas.

### ITER-3 — Migrar elementwise

Migrar binary, scalar, unary, astype y materialización de vistas en grupos pequeños. Mantener temporalmente el camino anterior como referencia de pruebas, no como fallback silencioso permanente.

**Aceptación:** comparación diferencial, overflow, IEEE-754, ASan/UBSan y benchmark antes/después.

### ITER-4 — Reducciones y matmul

Diseñar planes independientes. Para reducciones, conservar acumuladores estables. Para matmul, añadir blocking después de medir y mantener un kernel portable de referencia.

### ITER-5 — Autograd y capas NN

Migrar acumulación y reducción de gradientes al motor de recorrido. Evaluar asignación diferida de gradientes como cambio separado, con mediciones de memoria.

## 8. Matriz mínima de pruebas del iterador

- Rank 0 (escalar) y rank 1.
- Dimensiones de tamaño uno y dimensiones vacías en distintas posiciones.
- `[M,N] + [N]`.
- `[M,1] + [1,N]`.
- Broadcasting con dimensiones líderes.
- Operando contiguo y operando transpuesto.
- Slices con step positivo mayor que uno.
- Vista con offset distinto de cero.
- Combinación de dos operandos no contiguos.
- Shapes incompatibles.
- Dtypes mixtos y reglas de promoción.
- Overflow entero y valores flotantes especiales.
- Resultado row-major independiente de layout de entrada.
- Alias y vida útil del storage tras materialización.

Los tests deben usar oráculos independientes y comparar valores, shape, dtype y excepciones. El benchmark no sustituye a las pruebas de corrección.

## 9. Riesgos y decisiones que quedan fuera

- **Storage personalizado/alineado:** aplazado hasta medir allocator, coste de copias y requisitos SIMD.
- **Buffer pool/workspace:** aplazado; necesita reglas de lifetime y no aliasing.
- **Paralelismo:** aplazado hasta tener kernels correctos y granularidad medida.
- **SIMD explícito:** aplazado hasta tener baseline de compilador y comparación por CPU.
- **GPU:** fuera de esta migración; la separación storage/plan crea una frontera útil, pero no constituye soporte GPU.
- **Broadcast views públicas:** fuera de alcance y no necesarias para broadcasting de operaciones.
- **ABI binaria:** no hay garantía de ABI estable declarada; aun así, preservar compatibilidad de fuente es requisito.

## 10. Criterios de aprobación del diseño

- [x] Mantiene la API pública de Tensor.
- [x] Mantiene storage compartido y semántica de aliasing.
- [x] No introduce vistas solapadas ni strides negativos.
- [x] Broadcasting se resuelve mediante strides efectivos internos.
- [x] Evita índices y vectores temporales por elemento.
- [x] Separa elementwise, reducciones y matmul.
- [x] Mantiene una ruta portable C++17.
- [x] Define migración incremental y criterios de aceptación.
- [ ] Prototipo implementado y comparado con baseline.
- [ ] Pruebas y sanitizadores ejecutados en el HEAD de migración.
- [ ] Rendimiento demostrado en más de un tamaño y layout.

**Conclusión:** el diseño está listo para revisión e implementación incremental. No se declara mejora de rendimiento hasta que ITER-2/ITER-3 estén implementados, probados y medidos.
