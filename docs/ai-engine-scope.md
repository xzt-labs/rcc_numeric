# RCC: alcance del motor de IA

## Objetivo

RCC será un motor numérico y de IA implementado principalmente en C++17, con una API Python idiomática para construir, entrenar, ajustar y ejecutar modelos. NumPy podrá utilizarse como referencia de validación e interoperabilidad opcional, pero no como dependencia del runtime numérico.

La meta es alcanzar paridad funcional explícita en las áreas seleccionadas para IA. No se promete reemplazar todo NumPy, PyTorch ni sus ecosistemas; cada operación, formato y arquitectura compatible deberá estar implementada y validada.

## Arquitectura objetivo

- C++17: almacenamiento, tensor engine, operaciones, álgebra lineal, autograd y kernels.
- CPU: backend de referencia portable y primer backend optimizado.
- Python: paquete instalable con bindings C++ y API de alto nivel.
- Interoperabilidad: buffers, NumPy opcional y DLPack cuando se valide ownership y lifetime.
- GPU: backend futuro tras estabilizar contratos y medir necesidades.
- Modelos: tokenizer, loaders, runtime y entrenamiento con compatibilidad declarada por arquitectura/formato.

## Límites del proyecto

- CPU será el primer backend; la arquitectura debe permitir añadir GPU después.
- NumPy no será dependencia del runtime C++ ni de la ruta numérica de RCC.
- No se afirmará compatibilidad con un formato/modelo hasta implementar su loader y validarlo con artefactos reales.
- Una etapa no se considera terminada solo por compilar: requiere pruebas funcionales, numéricas, de límites y sanitizadores.
- Las pruebas locales del usuario se ejecutan únicamente por el usuario; se entregarán comandos reproducibles.
- No se marcará paridad total con frameworks externos; se publicará una matriz verificable de compatibilidad.

## Estado de implementación

### 1. Tensor Engine — base implementada

Incluye tensores, formas, strides, vistas, slicing, reshape, transpose, swapaxes, moveaxis, broadcasting, promoción de tipos, validación de memoria, materialización contigua y acceso a punteros solo para tensores contiguos.

Pendiente: contratos completos de dtypes/promoción/overflow, indexación avanzada, iteración, asignadores y auditoría más extensa de memoria y aliasing.

### 2. Operaciones numéricas y álgebra lineal — base implementada

Incluye operaciones elementales, reducciones, matmul vectorial/matricial y batched con broadcasting. Existe un fast path CPU para matrices 2D contiguas y un benchmark reproducible.

Pendiente: operaciones adicionales, kernels SIMD/bloqueados, BLAS/LAPACK opcional, mediciones en hardware objetivo y referencias numéricas más amplias.

### 3. Autograd — primera implementación funcional

Incluye grafo reverse-mode, acumulación de gradientes, broadcasting backward, reshape/transpose/contiguous, operaciones elementales, reducciones, matmul 2D, activaciones, softmax/log-softmax, LayerNorm, RMSNorm, RoPE y scaled dot-product attention con gradientes de Q/K/V.

Pendiente: ampliar cobertura, control de memoria del grafo, gradientes de otros kernels, gradcheck exhaustivo y API Python.

### 4. Neural network primitives — base implementada

Incluye ReLU, sigmoid, tanh, GELU, SiLU, softmax, log-softmax, LayerNorm, RMSNorm, atención escalada, máscara causal y RoPE.

Pendiente: módulos y parámetros más completos, convoluciones si se requieren, dropout, inicializadores y API Python.

### 5. Training — primera ruta funcional

Incluye MSE, BCE with logits, Cross Entropy, SGD, Momentum, Adam, AdamW, clipping de norma, StepLR, Linear, Embedding, TensorDataset secuencial y una prueba de entrenamiento end-to-end.

Los checkpoints guardan/cargan parámetros de modelo con validación transaccional. Pendiente: persistir estados completos, reanudación exacta, DataLoader/samplers, mixed precision y API Python.

### 6. Inference runtime — prototipo funcional

Incluye DecoderModel con embedding, TransformerBlock, proyección de logits y generación incremental con KVCache por capa. El muestreo admite greedy, temperature, top-k, top-p y repetition penalty; existe una prueba de comparación contra generación de contexto completo.

Pendiente: loaders externos, tokenizer, ventanas de contexto, batching y evaluación con modelos reales.

### 7. Fine-tuning — base inicial

LoRALinear congela los pesos base y entrena matrices adaptadoras de bajo rango. Pendiente: entrenamiento LoRA end-to-end en modelo real, checkpoints de adaptadores y QLoRA.

### 8. Python API — no implementada

Pendiente: bindings, paquete instalable, API Tensor idiomática, autograd, módulos, optimizadores, datasets, entrenamiento, interoperabilidad y wheels. Ver [hoja de ruta completa](python-ai-parity-roadmap.md).

### 9. Backends y rendimiento — inicial

CPU es el backend disponible. Hay un fast path de matmul 2D y un benchmark reproducible separado.

Pendiente: SIMD, paralelismo, asignación optimizada y backend GPU.

## Criterios globales de aceptación

- Referencias numéricas independientes con tolerancias explícitas.
- Pruebas de límites, tensores vacíos, escalares, vistas no contiguas y errores.
- ASan/UBSan y regresión completa; TSan para concurrencia.
- Gradientes contrastados con diferencias finitas.
- Entrenamiento reproducible con pérdida decreciente y recuperación completa de checkpoints.
- Inferencia reproducible frente a referencia para cada formato/modelo declarado compatible.
- Pruebas de API Python en entorno limpio y pruebas de interoperabilidad/lifetime.
- Benchmarks separados de las pruebas de corrección.
- Documentar claramente lo que todavía no está implementado.

## Protocolo de desarrollo

- Trabajar en ramas de desarrollo sin modificar `main`.
- Reutilizar APIs y componentes existentes; evitar duplicar motores.
- Añadir pruebas junto con cada capacidad.
- Ejecutar la suite completa aplicable en CI remota y sanitizadores.
- Revisar diff, contratos, errores y cobertura antes de actualizar la PR.
- Distinguir pruebas remotas de pruebas locales.
- No fusionar ramas ni alterar historial destructivamente.
