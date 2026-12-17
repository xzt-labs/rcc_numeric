# Auditoría inicial — RCC Core

**Fecha:** 2026-12-17  
**Rama auditada:** `codex/ai-engine-core`  
**Alcance:** inspección estática de los contratos y la implementación del núcleo tensorial, operaciones, promoción numérica, álgebra lineal, pruebas y CI.  
**Estado:** auditoría inicial; no equivale a aceptación del Core.

## 1. Resumen ejecutivo

RCC ya contiene una base funcional considerable: almacenamiento compartido de tensores, vistas, strides en bytes, slicing positivo, reshape, transpose, broadcasting, operaciones elementales, promociones, reducciones y matmul vectorial/matricial/batched. También hay pruebas separadas para tensores, operaciones, promoción de tipos y álgebra lineal.

La auditoría detecta dos problemas de contrato que deben resolverse antes de considerar cerrado el núcleo numérico:

1. **Desbordamiento entero con comportamiento indefinido.** Las operaciones binarias usan `std::plus`, `std::minus` y `std::multiplies` sobre el tipo de salida promovido. Cuando ese tipo es entero con signo, un resultado fuera de rango incurre en comportamiento indefinido de C++. No existe una política pública uniforme de detección/rechazo para estas operaciones.
2. **Conjunto de tipos aceptados más amplio que el conjunto realmente soportado.** `Tensor<T>` admite cualquier `std::is_arithmetic_v<T>`, pero `dtype_name<T>()` solo identifica float, double, int32_t e int64_t. Tipos aritméticos adicionales pueden construir un Tensor, aunque no tengan una identidad dtype válida; `vector<bool>` también requiere tratamiento especial por su referencia proxy.

No se debe corregir esto con conversiones silenciosas ni saturación implícita. Primero hay que fijar la matriz de tipos y la política de overflow; después implementar y probar los contratos.

## 2. Inventario confirmado

| Área | Implementación observada | Estado de auditoría |
|---|---|---|
| Almacenamiento | `shared_ptr<vector<T>>`, propiedad compartida entre vistas | Implementado; falta formalizar ciclo de vida y aliasing |
| Shape y tamaño | Producto comprobado y tratamiento de dimensiones cero | Implementado; ampliar casos extremos |
| Strides | Strides en bytes, no negativos; offsets comprobados | Implementado parcialmente; no admite strides negativos |
| Vistas | slice con step positivo, transpose, swapaxes, moveaxis, expand_dims, squeeze | Implementado; falta matriz exhaustiva de invariantes |
| Contigüidad | Detección, materialización y `data_ptr` condicionado a contigüidad | Implementado |
| Broadcasting | Cálculo de shape e índices | Implementado; ampliar pruebas diferenciales |
| Tipos | float32, float64, int32, int64 identificados nominalmente | Contrato incompleto frente a la plantilla genérica |
| Promoción | Reglas tensor-tensor y tensor-escalar | Implementado; falta matriz completa de combinaciones y conversiones |
| Operaciones | Suma, resta, multiplicación, división, sqrt, exp y log | Implementado; overflow entero sin política segura |
| Reducciones | sum, mean, variance, stddev, min y max, globales y por eje | Implementado; revisar acumulación, NaN/Inf y tipos |
| Álgebra lineal | matmul vectorial, matricial y batched con broadcasting | Implementado; fast path 2D contiguo |
| SIMD / paralelismo | No hay kernels SIMD ni ejecución CPU paralela | Pendiente |
| Sanitizadores | Script ASan/UBSan para las 17 suites y job CI | Configurados; deben verificarse en HEAD actual |
| Benchmarks | Benchmark separado de matmul | Base inicial; no demuestra rendimiento general |

## 3. Hallazgos técnicos

### RCC-CORE-001 — Overflow de operaciones enteras

**Prioridad:** alta.  
**Evidencia:** `include/rcc/operations.hpp`, funciones binarias y escalares. La salida de operaciones enteras puede continuar siendo un tipo entero con signo y se ejecuta mediante operadores aritméticos C++ ordinarios.

**Riesgo:** overflow de suma, resta o multiplicación puede producir comportamiento indefinido. ASan no lo detecta; UBSan puede detectarlo si el caso está cubierto y se ejecuta.

**Acción requerida:**
- Definir la política por operación y dtype: detectar y lanzar `overflow_error`, o definir otra semántica explícita.
- No introducir saturación silenciosa.
- Implementar operaciones checked sin provocar primero el overflow.
- Añadir casos de límite para int32 e int64: máximo + 1, mínimo - 1, multiplicaciones positivas/negativas y operaciones escalares.
- Ejecutar UBSan sobre esos casos.

### RCC-CORE-002 — Restricción inconsistente de tipos

**Prioridad:** alta.  
**Evidencia:** `Tensor<T>` usa `std::is_arithmetic_v<T>`, mientras `dtype_name<T>()` solo reconoce float, double, int32_t e int64_t.

**Riesgo:** el sistema acepta tipos que no puede describir de forma coherente. La promoción mediante `std::common_type_t` puede producir tipos fuera del conjunto nominal. `bool` además tiene particularidades por `std::vector<bool>`.

**Acción requerida:**
- Establecer una lista explícita de dtypes soportados por el Core.
- Restringir `Tensor<T>` y las promociones a esa lista, o implementar soporte completo para cada tipo adicional.
- Añadir pruebas de compilación y pruebas de identidad dtype.
- Documentar conversiones permitidas, pérdida de precisión y reglas entre signed/unsigned.

### RCC-CORE-003 — Contrato de strides y vistas

**Prioridad:** media.  
**Evidencia:** los strides son `ptrdiff_t` expresados en bytes; el constructor de vistas y el acceso rechazan strides negativos. Las vistas actuales derivan del almacenamiento compartido y de operaciones de ejes/slicing.

**Riesgo:** la restricción es válida como decisión inicial, pero debe estar declarada como contrato. No debe confundirse con soporte completo de vistas tipo NumPy.

**Acción requerida:**
- Documentar strides positivos/no negativos y aliasing de vistas.
- Auditar invariantes de offset, límites y almacenamiento compartido para cada constructor de vista.
- Añadir pruebas de composición de vistas, vistas vacías, offset al final del storage, strides cero si se permiten internamente y mutación compartida.
- Mantener strides negativos fuera de alcance hasta diseñar y probar correctamente su cálculo de límites.

### RCC-CORE-004 — Cobertura numérica y de referencia

**Prioridad:** media.  
**Evidencia:** hay pruebas para operaciones comunes, promoción, vistas, reducciones, matmul y algunos extremos de float. La suite no demuestra por sí sola cobertura completa de todas las combinaciones de dtype, shape, layout y valores especiales.

**Acción requerida:**
- Definir una matriz de pruebas por operación × dtype × layout × casos límite.
- Contrastar resultados con una referencia independiente, con tolerancias explícitas.
- Incluir NaN, ±Inf, ±0, subnormales, límites representables, formas escalares/vacías y vistas no contiguas.
- Añadir pruebas diferenciales y fuzzing determinista para shapes, strides y operaciones.

### RCC-CORE-005 — Rendimiento CPU

**Prioridad:** media, después de fijar corrección.  
**Evidencia:** matmul dispone de un camino rápido para matrices 2D contiguas; el resto usa rutas portables. No hay SIMD ni paralelismo CPU implementado.

**Acción requerida:**
- Establecer benchmarks base antes de optimizar.
- Separar mediciones de corrección.
- Añadir kernels bloqueados/SIMD y paralelismo solo después de conservar la ruta de referencia y comparar resultados.
- Medir en el hardware objetivo antes de declarar una mejora.

## 4. Cobertura de pruebas observada

Existen suites separadas para:
- tensor y manipulación de formas/ejes;
- operaciones y promoción tensor-tensor/escalar;
- álgebra lineal y reducciones;
- NN, autograd, optimizadores y pérdidas;
- checkpoints, entrenamiento, módulos, runtime, datos y sampling.

La CI declara:
- compilación y ejecución de todas las suites;
- headers públicos autocontenidos;
- GCC estricto con `-Werror`;
- Clang;
- ASan/UBSan;
- consumo del paquete CMake instalado.

**Advertencia:** que los jobs estén definidos no demuestra que hayan terminado correctamente para el HEAD actual. El estado histórico descrito en la PR señala ejecuciones que terminaron antes de iniciar los pasos y sin logs. No se atribuye ese resultado a un fallo del código ni a una validación satisfactoria.

## 5. Orden de trabajo propuesto

1. Cerrar el contrato de dtypes y promociones.
2. Resolver overflow entero y conversiones fuera de rango.
3. Completar auditoría de almacenamiento, offsets, strides, vistas y aliasing.
4. Completar matriz de operaciones y casos numéricos extremos.
5. Completar reducciones y álgebra lineal con referencias independientes.
6. Incorporar fuzzing y sanitizadores a los casos nuevos.
7. Establecer benchmarks reproducibles.
8. Diseñar e implementar SIMD/paralelismo CPU conservando una ruta portable.
9. Consolidar documentación, CI y criterios de aceptación.

## 6. Límites de esta auditoría

- Es una inspección estática de los archivos remotos de la rama indicada.
- No se ejecutó código ni pruebas en el equipo local del usuario.
- No se declara el Core aceptado ni estabilizado.
- No se modificó `main`, no se fusionó ninguna PR y no se ejecutaron pruebas hot/model.
- Los hallazgos deben convertirse en pruebas reproducibles antes de modificar la implementación.


## 7. Segunda pasada — contratos y cobertura añadida

Esta sección registra cambios propuestos en el HEAD de desarrollo; no equivale a validación ejecutada.

- [x] Tensor restringe dtypes a float32, float64, int32 e int64.
- [x] Operaciones enteras elementwise/escalar y matmul comprueban overflow.
- [x] sum de int32/int64 acumula en int64 y detecta overflow; mean/variance/stddev siguen siendo flotantes.
- [x] La construcción de Tensor valida tamaños direccionables antes de reservar memoria.
- [x] unravel_index y broadcast_index rechazan índices inválidos.
- [x] Promociones y escalares se restringen a dtypes declarados.
- [x] Se añadieron suites para reducciones enteras y límites de almacenamiento/indexación.
- [x] CI ASan/UBSan incorpora las suites de overflow enteras.

### Pendiente de aceptación

- [ ] CI completa GCC y Clang sobre este HEAD.
- [ ] ASan/UBSan satisfactorios en todas las suites críticas.
- [ ] Matriz diferencial de operaciones/dtypes/layouts.
- [ ] Fuzzing determinista de shapes, strides, índices y broadcasting.
- [ ] Benchmarks reproducibles y umbrales de regresión.
- [ ] SIMD/paralelismo tras validar y medir la ruta portable.
- [ ] Pruebas locales completas y aceptación del Core.

La conversión explícita entre los cuatro dtypes está disponible mediante Tensor::astype<U>(); la matriz exhaustiva de promociones y conversiones aún requiere pruebas diferenciales adicionales.


## 8. Tercera pasada — conversiones explícitas

- [x] Tensor::astype<U>() para float32, float64, int32 e int64.
- [x] float-to-integer: truncamiento hacia cero; rechazo de NaN, infinitos y valores fuera de rango.
- [x] integer-to-integer: rechazo de valores fuera de rango.
- [x] integer-to-float: conversión permitida con posible pérdida de precisión.
- [x] float-to-float: rechazo de overflow finito y preservación de NaN/Inf.
- [x] Pruebas para conversiones válidas, límites, valores no finitos y vistas no contiguas.

**Estado global del Core:** todavía no aceptado. SIMD, paralelismo CPU, matriz diferencial completa, fuzzing, benchmarks y CI con resultados de pasos/logs siguen abiertos. Las suites locales aún no se han ejecutado en el equipo del usuario.
