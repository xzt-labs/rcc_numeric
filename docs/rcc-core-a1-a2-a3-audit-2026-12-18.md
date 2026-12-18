# RCC Core — auditoría A1/A2/A3 (18-12-2026)

## Alcance y revisión

- Repositorio: `xzt-labs/rcc_numeric`
- Rama: `codex/rcc-ai-engine-core-migration-2026-12-17`
- Base revisada: `0df8b8033ce233e95dc4236dbc2665204d109156`
- Corrección de A1 incorporada durante esta auditoría: `7771104e846521927505f38f9ecfa2a54c143e2c`
- Pruebas de regresión: `c5302978439db6e8a5c2ea0e977f253878aee50b`
- Aclaración contractual: `8f300a42aa5d94d0d56fdbcadf7e9a3c4f2dcee0`

Se revisaron estáticamente `tensor.hpp`, `operations.hpp`, `linalg.hpp`, las suites de conversión/promoción/overflow/reducciones, las suites de Tensor/shape/ejes/linalg y los contratos A1/A2/A3.

## A1 — Contratos numéricos

### Hallazgo A1-CONV-001 — límites de conversión float-to-integer

**Severidad:** corrección funcional necesaria.

**Problema:** la implementación comparaba el valor flotante original con los límites del entero antes de truncar. Eso rechazaba valores como `INT32_MIN - 0.9`, aunque la conversión definida (truncamiento hacia cero) produce exactamente `INT32_MIN`, que sí es representable.

**Corrección:** aplicar `std::trunc` al valor promovido a `long double` y comprobar que el resultado truncado pertenece al intervalo del tipo destino. Los valores no finitos siguen rechazándose antes de la conversión.

**Regresión añadida:** se comprueba que `INT32_MIN - 0.9` convierte a `INT32_MIN`, que `INT32_MAX + 0.9` convierte a `INT32_MAX`, y que `INT32_MIN - 1.0` sigue lanzando `std::overflow_error`.

**Estado:** corregido en código y prueba añadida; pendiente ejecutar la nueva versión en el entorno local y CI.

### Resto de A1 revisado

La revisión estática no encontró otro defecto determinista en:
- promoción tensor-tensor y tensor-escalar de los cuatro dtypes soportados;
- comprobaciones de overflow para suma, resta y multiplicación enteras;
- acumulación de sumas enteras y producto entero de matrices;
- conversión integer-to-integer y float-to-float;
- propagación de NaN en min/max;
- política de vacíos y ejes en las reducciones inspeccionadas.

Esto no equivale a demostrar exhaustividad. Faltan pruebas diferenciales independientes y fuzzing numérico de operaciones y combinaciones de dtypes.

## A2 — Memoria y ownership

Se revisaron:
- límites de almacenamiento, conversión de tamaños a `ptrdiff_t`, suma/multiplicación comprobadas de offsets;
- validación de shape/strides/span y rechazo de strides negativos, cero en ejes no unitarios y layouts solapados;
- semántica shallow de copia, `clone()`, `contiguous()`, `data_ptr()` y `fill()`;
- vida de vistas después de destruir el tensor origen;
- slices vacíos al final de vistas escalonadas.

No se identificó otro defecto determinista en las rutas inspeccionadas. La regresión histórica del slice vacío escalonado ya está corregida y cubierta.

**Pendiente:** fuzzing de composición de vistas y layouts; TSan no aplica todavía como criterio de aceptación porque no existe contrato de escritura concurrente y las mutaciones concurrentes de aliases están explícitamente fuera de alcance. No se ha simulado `std::bad_alloc`; el contrato es propagarlo.

## A3 — Formas, strides y vistas

Se revisaron:
- `transpose/permute/swapaxes/moveaxis`;
- `expand_dims/squeeze`;
- `reshape/view/flatten/ravel`;
- slicing con step positivo, offsets y vistas vacías;
- direccionamiento multidimensional y contigüidad.

La lógica inspeccionada mantiene las reglas documentadas para los layouts generados por la API actual. No se encontró un segundo fallo concreto reproducible en esta revisión estática.

**Cobertura que falta para una aceptación más fuerte:**
- pruebas generativas deterministas de secuencias largas de permute/slice/reshape/materialización;
- comprobación diferencial de índices y valores frente a un modelo row-major independiente;
- generación de shapes vacíos y singleton en todas las posiciones, combinados con offsets y steps límite.

## Validación de ejecución

El commit base `0df8b80` pasó localmente, según los logs aportados:
- headers autocontenidos;
- 23 suites normales;
- 23 suites ASan/UBSan;
- GCC strict y CTest 23/23;
- Clang strict y CTest 23/23.

La corrección A1 de esta auditoría está en commits posteriores. Esos resultados anteriores no validan la corrección nueva. La ejecución de las pruebas sobre el HEAD actualizado queda pendiente. No se observan todavía runs de Actions asociados a los commits nuevos.

## Estado

- A1: un defecto de conversión identificado y corregido; pendiente validar la regresión.
- A2: revisión estática sin nuevo defecto concreto; fuzzing/composición adicional pendiente.
- A3: revisión estática sin nuevo defecto concreto; pruebas generativas/diferenciales pendientes.
- RCC Core: **no se declara terminado ni listo para producción**.
- `main` no se modificó ni se fusionó.
