> **HISTORICAL / SUPERSEDED:** This document describes an earlier objective that included a Python API, bindings and wheels. That is not the active RCC objective. The current project targets a C++ AI engine only; Python libraries are external references and optional development-time validation tools, not runtime dependencies. Follow [the active C++ AI engine scope](ai-engine-scope.md) and [the A2 capability assessment](rcc-cpp-ai-capability-assessment-a2.md) for current decisions.

# RCC — Hoja de ruta de implementación hasta una API Python para IA

**Rama de desarrollo:** `codex/ai-engine-core`  
**Objetivo:** completar el motor numérico C++ y construir una API Python utilizable para investigación, desarrollo, entrenamiento, ajuste e inferencia de modelos de IA.  
**Principio:** no declarar equivalencia total con NumPy, PyTorch o cualquier framework. RCC alcanzará una matriz de compatibilidad funcional explícita, probada y versionada.

## Definición de terminado global

Una capacidad solo se marca como terminada cuando:
- existe un contrato público documentado;
- hay implementación real, no solo interfaz o stub;
- hay pruebas unitarias, integración, casos límite y regresión;
- se validan errores, memoria y concurrencia cuando aplique;
- hay comparación numérica independiente con tolerancias declaradas;
- pasa CI en compiladores/plataformas soportados;
- tiene benchmark si afecta rendimiento;
- existe ejemplo ejecutable y documentación de límites;
- no depende accidentalmente de NumPy en runtime;
- la API C++ y la API Python presentan semántica coherente.

No se marca una fase completa por compilar, por tener clases declaradas o por pasar únicamente pruebas felices.

---

# A. RCC CORE — NÚCLEO MATEMÁTICO

## A1. Auditoría y contratos
- [ ] Inventariar todos los headers, APIs públicas, dependencias y componentes duplicados.
- [ ] Revisar invariantes de cada clase y función pública.
- [ ] Definir política de compatibilidad semántica y versionado.
- [ ] Definir errores, excepciones y garantías de seguridad.
- [ ] Documentar propiedad, aliasing, mutabilidad y vida útil.
- [ ] Definir dtypes oficiales y matriz de promoción.
- [ ] Definir semántica de overflow entero, división, NaN, Inf y valores especiales.
- [ ] Definir tolerancias numéricas por operación.
- [ ] Crear matriz de trazabilidad requisito → implementación → pruebas.

## A2. Memoria y almacenamiento
- [ ] Contrato de propiedad y ciclo de vida del almacenamiento.
- [ ] Separar Storage, Tensor metadata y Tensor view cuando convenga.
- [ ] Capacidad, tamaño lógico, offset y límites físicos validados.
- [ ] Alineación de memoria configurable y comprobada.
- [ ] Asignador CPU y política de asignación.
- [ ] Reutilización de buffers y workspace.
- [ ] Memoria compartida entre vistas con reglas de aliasing explícitas.
- [ ] Copia profunda y copia superficial claramente diferenciadas.
- [ ] Operaciones in-place seguras y restricciones de aliasing.
- [ ] Detección de uso inválido y excepciones consistentes.
- [ ] Contadores/diagnóstico opcional de memoria.
- [ ] Pruebas de vida útil, vistas supervivientes, asignación y liberación.

## A3. Tensor, shape, strides y vistas
- [ ] Contrato de shape, rank, tamaño y tensor escalar.
- [ ] Strides positivos y validación de límites.
- [ ] Decidir y documentar soporte de strides negativos.
- [ ] Strides cero/broadcast views con semántica de solo lectura o reglas seguras.
- [ ] Offset y span físico calculados sin overflow.
- [ ] Contigüidad y formatos de memoria.
- [ ] reshape, flatten, ravel y view.
- [ ] transpose, permute, swapaxes y moveaxis.
- [ ] squeeze y expand_dims.
- [ ] slicing completo, step y límites.
- [ ] Indexación entera, por rangos, máscaras e índices avanzados (según alcance).
- [ ] gather, scatter y take.
- [ ] concat, stack, split, chunk y repeat.
- [ ] broadcast_to y expand.
- [ ] clone, copy, contiguous y detach de almacenamiento.
- [ ] Iteradores y recorrido eficiente.
- [ ] Pruebas de composición de vistas y aliasing.

## A4. Dtypes y conversiones
- [ ] Definir soporte inicial: bool, int8, uint8, int16, int32, int64, float32 y float64, según viabilidad.
- [ ] Evaluar float16 y bfloat16 para IA.
- [ ] Definir tipos de acumulación para reducciones y matmul.
- [ ] Matriz de promoción tensor-tensor y tensor-escalar.
- [ ] Conversiones explícitas y cast seguro.
- [ ] Detección de conversiones fuera de rango.
- [ ] Política para NaN/Inf al convertir a enteros.
- [ ] Endianness y representación serializada.
- [ ] Identidad dtype estable en C++, Python y archivos.
- [ ] Rechazar tipos no soportados en compilación o en frontera API.

## A5. Operaciones matemáticas
- [ ] Suma, resta, producto, división y potencia.
- [ ] Operaciones in-place.
- [ ] Negación, abs, reciprocal y clamp.
- [ ] Comparaciones y operaciones lógicas.
- [ ] min/max elementwise y reductions.
- [ ] where, maximum, minimum y copysign.
- [ ] exp, exp2, log, log2, log10.
- [ ] sqrt, rsqrt, sin, cos, tan, erf.
- [ ] isfinite, isnan, isinf y signbit.
- [ ] Reducciones sum, prod, mean, min, max.
- [ ] Variance, std, norm y argmin/argmax.
- [ ] Cumsum, cumprod y logsumexp.
- [ ] Softmax y log_softmax.
- [ ] Broadcasting coherente para todas las operaciones.
- [ ] Política explícita para división por cero y valores especiales.

## A6. Seguridad numérica
- [ ] Operaciones enteras checked para suma/resta/producto.
- [ ] Overflow detectado antes de ejecutar la operación peligrosa.
- [ ] Conversiones checked.
- [ ] Evitar overflow en índices, strides, offsets y tamaños.
- [ ] Algoritmos estables para reducciones y estadísticas.
- [ ] Acumulación de mayor precisión cuando corresponda.
- [ ] Tolerancias absolutas/relativas y comparación ULP cuando aplique.
- [ ] Pruebas de subnormales, ±0, NaN, ±Inf y límites representables.
- [ ] Comportamiento reproducible documentado.

## A7. Álgebra lineal
- [ ] Matmul de vectores, matrices y lotes.
- [ ] Dot, outer y tensordot.
- [ ] Matrices transpuestas y no contiguas.
- [ ] Batch broadcasting.
- [ ] Gemm y kernels de producto optimizados.
- [ ] Factorización LU.
- [ ] QR.
- [ ] Cholesky.
- [ ] SVD.
- [ ] Eigenvalores/eigenvectores simétricos.
- [ ] Solve y least squares.
- [ ] Inversa y determinante.
- [ ] Normas y condicionamiento.
- [ ] Validación contra BLAS/LAPACK u otra referencia independiente.
- [ ] Definir qué operaciones requieren backend externo opcional.

## A8. CPU, SIMD y paralelismo
- [ ] Backend CPU de referencia portable.
- [ ] Despacho por capacidades de CPU.
- [ ] SIMD: SSE/AVX/AVX2/AVX-512/NEON según plataforma.
- [ ] Kernel escalar de fallback obligatorio.
- [ ] Matmul bloqueado y optimización de caché.
- [ ] Paralelismo por operaciones con umbrales de tamaño.
- [ ] Pool de hilos configurable.
- [ ] Control de oversubscription y afinidad opcional.
- [ ] Reducciones paralelas reproducibles cuando se solicite.
- [ ] Evitar data races y false sharing.
- [ ] Medir throughput, latencia y escalabilidad.
- [ ] Comparar siempre contra ruta de referencia.

## A9. Calidad, pruebas y aceptación del Core
- [ ] Unit tests por dtype y operación.
- [ ] Tests de integración de operaciones compuestas.
- [ ] Casos extremos y entradas inválidas.
- [ ] Fuzzing determinista de shape, strides e índices.
- [ ] ASan, UBSan y, cuando aplique, TSan.
- [ ] Valgrind o herramientas equivalentes como validación complementaria.
- [ ] Tests diferenciales con NumPy como oráculo de desarrollo, no dependencia runtime.
- [ ] CI GCC y Clang; MSVC si se declara soporte Windows.
- [ ] Headers autocontenidos y paquete CMake instalable.
- [ ] Benchmarks de operaciones, reducciones y álgebra lineal.
- [ ] Documentación de API y ejemplos.
- [ ] Revisión de ABI/API y política de versiones.
- [ ] Aceptación y estabilización del Core.

---

## A10. Lista operativa de cierre

La lista de verificación detallada, con estado de implementación y tareas pendientes por memoria, Tensor, dtypes, operaciones, álgebra lineal, CPU, pruebas y aceptación, se mantiene en [RCC Core — Lista operativa de cierre](rcc-core-remaining-checklist.md). Esta lista complementa A1–A9 y no sustituye los criterios de terminado.

# B. AUTOGRAD — DIFERENCIACIÓN AUTOMÁTICA

- [ ] Definir contrato de Variable, Tensor, Node y Graph.
- [ ] Backward con acumulación correcta.
- [ ] Liberación del grafo y retain_graph.
- [ ] No-grad / inference mode.
- [ ] Detach y stop-gradient.
- [ ] Gradientes para todas las operaciones soportadas.
- [ ] Broadcasting backward.
- [ ] Views backward: slice, transpose, reshape, gather y scatter.
- [ ] Matmul y álgebra lineal backward.
- [ ] Activaciones, normalización, softmax y atención.
- [ ] Gradientes de segundo orden si se incluyen en el alcance.
- [ ] Gradient checkpointing.
- [ ] Hooks de gradiente.
- [ ] Detección de gradientes no definidos/no finitos.
- [ ] Finite differences y gradcheck automatizado.
- [ ] Pruebas de memoria de grafos largos.
- [ ] Compatibilidad semántica C++/Python.

# C. NEURAL NETWORK ENGINE

- [ ] Module y Parameter con registro jerárquico.
- [ ] train/eval y propagación de modo.
- [ ] state_dict/load_state_dict.
- [ ] Linear y Embedding.
- [ ] Conv1d/2d y pooling si el alcance de modelos lo requiere.
- [ ] Activaciones y funciones de pérdida.
- [ ] LayerNorm, RMSNorm y BatchNorm.
- [ ] Dropout con RNG reproducible.
- [ ] Multi-head attention.
- [ ] Transformer encoder/decoder y bloques reutilizables.
- [ ] RoPE y otras codificaciones posicionales.
- [ ] Máscaras de atención y padding.
- [ ] Inicializadores.
- [ ] Param groups y weight tying.
- [ ] Pruebas forward/backward y comparación con referencias.

# D. ENTRENAMIENTO

- [ ] Dataset y DataLoader.
- [ ] Samplers secuenciales, aleatorios y distribuidos (si se implementa).
- [ ] Batching, shuffle, drop_last y reproducibilidad.
- [ ] SGD, Momentum, Adam y AdamW.
- [ ] Scheduler y warmup.
- [ ] Gradient clipping.
- [ ] Acumulación de gradientes.
- [ ] Mixed precision y loss scaling.
- [ ] Entrenamiento con evaluación/validación.
- [ ] Métricas, callbacks y logging.
- [ ] Early stopping.
- [ ] Guardado atómico de checkpoints.
- [ ] Persistencia de modelo, optimizer, scheduler, RNG y estado del trainer.
- [ ] Reanudación exacta de entrenamiento.
- [ ] Reproducibilidad y pruebas end-to-end.
- [ ] Perfilado de memoria y rendimiento.

# E. API PYTHON — OBJETIVO DE PARIDAD FUNCIONAL

## E1. Empaquetado e integración
- [ ] Crear paquete instalable `rcc` (o nombre final sin conflicto).
- [ ] Bindings C++ con pybind11 o tecnología equivalente justificada.
- [ ] Construcción mediante pyproject.toml y backend moderno.
- [ ] Wheels para versiones/plataformas Python declaradas.
- [ ] Build editable para desarrollo.
- [ ] CMake mantiene la biblioteca C++ independiente.
- [ ] Python opcional: no rompe compilación C++ si no está instalado.
- [ ] Gestión de errores C++ → excepciones Python.
- [ ] Liberar GIL en kernels largos y seguros.
- [ ] Controlar vida útil de memoria y ownership entre Python/C++.
- [ ] Soporte de buffers Python y protocolo DLPack cuando esté validado.
- [ ] Interoperabilidad NumPy sin convertir NumPy en dependencia del runtime.
- [ ] Instalación limpia en entorno virtual y CI.

## E2. API Tensor Python
- [ ] `rcc.tensor()`, `rcc.zeros()`, `ones()`, `empty()`, `full()`.
- [ ] `arange()`, `linspace()`, `eye()`.
- [ ] Shape, ndim, size, dtype, strides, device y requires_grad.
- [ ] Indexación y slicing idiomáticos.
- [ ] Operadores Python: +, -, *, /, @, ** y comparaciones.
- [ ] Métodos reshape, transpose, squeeze, unsqueeze, flatten y contiguous.
- [ ] Conversión a/from listas y buffers.
- [ ] `item()`, `tolist()`, `numpy()`/interoperabilidad opcional.
- [ ] Representación legible y depuración.
- [ ] Semántica clara de copia, vista e in-place.
- [ ] Type hints y stubs para IDE.

## E3. API funcional Python
- [ ] Operaciones elementwise y broadcasting.
- [ ] Reducciones y álgebra lineal.
- [ ] Funciones matemáticas y estadísticas.
- [ ] Random API con generadores y seeds.
- [ ] Inicializadores.
- [ ] Funciones de pérdida.
- [ ] Operaciones de NN y atención.
- [ ] API coherente y documentada.

## E4. Autograd Python
- [ ] `requires_grad`, `grad` y `backward()`.
- [ ] `no_grad()` e `inference_mode()`.
- [ ] `detach()`.
- [ ] `Parameter`.
- [ ] Gradcheck accesible desde Python.
- [ ] Excepciones y errores de grafo idiomáticos.
- [ ] Pruebas equivalentes a C++.

## E5. Módulos y entrenamiento Python
- [ ] `nn.Module`, registro de parámetros y submódulos.
- [ ] `nn.Linear`, `Embedding`, normalización y atención.
- [ ] `nn.Sequential` y bloques Transformer.
- [ ] `optim.SGD`, `Adam`, `AdamW`.
- [ ] `Dataset`, `DataLoader` y samplers.
- [ ] Loop de entrenamiento Python.
- [ ] Checkpoints y reanudación desde Python.
- [ ] Ejemplos de clasificación, regresión y lenguaje.
- [ ] Compatibilidad con notebooks y scripts.

## E6. Ecosistema Python
- [ ] Documentación Python con tutoriales progresivos.
- [ ] Tipado estático y pruebas de API pública.
- [ ] Integración con pytest.
- [ ] Interoperabilidad con NumPy para entrada/salida y validación.
- [ ] Integración DLPack con frameworks externos cuando sea posible.
- [ ] Profiling y diagnóstico.
- [ ] Publicación de wheels y versionado semántico.
- [ ] Política de compatibilidad de Python y dependencias.

---

# F. IA: MODELOS, FORMATOS E INFERENCIA

- [ ] Tokenizer: vocabulario, BPE y validación con fixtures.
- [ ] Loader GGUF validado contra archivos reales.
- [ ] Loader Safetensors validado contra archivos reales.
- [ ] Mapeo de arquitecturas y nombres de pesos.
- [ ] Configuración y metadatos de modelos.
- [ ] Embeddings y positional encodings.
- [ ] Transformer decoder y variantes declaradas.
- [ ] KV cache con gestión de memoria y contexto.
- [ ] Prefill y decode incremental.
- [ ] Sampling greedy, temperature, top-k y top-p.
- [ ] Stop tokens, EOS y límites de contexto.
- [ ] Cuantización de pesos: definir formatos y precisión antes de implementar.
- [ ] Inferencia batch y múltiples solicitudes.
- [ ] Evaluación de perplexity y conjuntos de pruebas.
- [ ] Comparación de logits/token con implementación de referencia.
- [ ] LoRA end-to-end.
- [ ] QLoRA solo después de cuantización y entrenamiento base validados.
- [ ] Documentar modelos y arquitecturas realmente compatibles.

# G. BACKENDS Y OPERACIÓN

- [ ] CPU portable como backend obligatorio.
- [ ] Backend GPU con abstracción estable (CUDA primero si hardware/recursos lo justifican).
- [ ] Gestión de streams y sincronización.
- [ ] Transferencias host/device.
- [ ] Memoria de dispositivo y allocator.
- [ ] Kernels GPU para operaciones prioritarias.
- [ ] Tests de equivalencia CPU/GPU.
- [ ] Detección de capacidades disponibles.
- [ ] Fallback automático explícito y observable.
- [ ] Profiling y benchmarks por backend.
- [ ] No declarar soporte de acelerador sin CI/hardware de validación.

# H. DOCUMENTACIÓN, RELEASE Y ESTABILIZACIÓN

- [ ] Referencia C++.
- [ ] Referencia Python.
- [ ] Tutoriales de tensor, autograd, NN, entrenamiento e inferencia.
- [ ] Guías de instalación por plataforma.
- [ ] Guía de rendimiento y diagnóstico.
- [ ] Tabla de compatibilidad de dtypes, operaciones, backends y formatos.
- [ ] Política de versiones y deprecaciones.
- [ ] CI completa y reproducible.
- [ ] Pruebas de instalación desde wheel en entorno limpio.
- [ ] Auditoría de seguridad de loaders y formatos binarios.
- [ ] Licencias y atribución de dependencias.
- [ ] Release candidate.
- [ ] Pruebas de usuario y corrección de regresiones.
- [ ] Estabilización y release 1.0 cuando se cumplan los criterios.

---

## Orden de ejecución obligatorio

1. Core numérico y seguridad de memoria.
2. Contratos y cobertura del Core.
3. Autograd completo.
4. Módulos y primitivas neuronales.
5. Entrenamiento y persistencia recuperable.
6. API Python del Tensor Engine.
7. API Python de autograd/NN/optimización.
8. Tokenizer y loaders de modelos.
9. Inferencia real y fine-tuning validado.
10. Backends acelerados.
11. Empaquetado, documentación, CI y estabilización.

Las fases pueden solaparse solo cuando sus contratos estén estables. No se debe construir la capa Python sobre APIs C++ que todavía cambian sin control.

## Alcance y honestidad técnica

El objetivo es una plataforma de IA propia, con ergonomía Python y capacidades numéricas comparables en las áreas seleccionadas. No se promete reemplazar todo NumPy/PyTorch, ni compatibilidad automática con sus modelos, operadores o extensiones. Cada compatibilidad se declara únicamente después de pruebas verificables.

## Restricción de ejecución local

El desarrollo remoto puede crear ramas, código, pruebas y documentación. Las pruebas que requieran el equipo local del usuario, hardware específico o modelos locales se entregan como comandos reproducibles y quedan pendientes hasta que el usuario las ejecute.
