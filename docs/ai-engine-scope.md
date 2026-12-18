# RCC: alcance del motor de IA en C++

## Objetivo

RCC será un motor numérico y de IA implementado en C++17. El objetivo es trasladar a C++ las capacidades de bibliotecas y proyectos del ecosistema Python que sean necesarias para construir, entrenar, ajustar y ejecutar modelos de IA.

Python, NumPy, PyTorch, SciPy, Transformers y tokenizers serán referencias de algoritmos, contratos, formatos y resultados. **No son dependencias de ejecución ni se construirá una API Python como objetivo de este proyecto.** Podrán utilizarse herramientas Python de forma externa para generar fixtures y comparar resultados durante el desarrollo.

No se pretende reemplazar todo el ecosistema de esas bibliotecas. Se implementará el subconjunto necesario para las capacidades de IA que RCC declare compatibles y valide.

## Arquitectura objetivo

- C++17: almacenamiento, tensor engine, operaciones, álgebra lineal, autograd, módulos, entrenamiento e inferencia.
- CPU: backend portable inicial y ruta de referencia.
- Modelos: tokenizers, loaders, configuración y mapeo de pesos con compatibilidad declarada por formato y arquitectura.
- Runtime: prefill, decode incremental, KV cache, muestreo y gestión de contexto.
- Fine-tuning: entrenamiento base y adaptadores, con formatos y precisiones explícitos.
- GPU: backend futuro; no bloquear el primer camino de inferencia CPU.
- Validación: oráculos externos opcionales y pruebas reproducibles; sin dependencia Python en el binario/runtime.

## Límites del proyecto

- CPU es el primer backend; la arquitectura debe permitir añadir GPU después.
- NumPy/PyTorch/SciPy no serán dependencias del runtime C++.
- No se afirmará compatibilidad con un formato o modelo hasta implementar su loader/mapeo y validarlo con artefactos reales.
- Una etapa no se considera terminada solo por compilar: requiere pruebas funcionales, numéricas, de límites y sanitizadores.
- Las pruebas locales del usuario se ejecutan únicamente por el usuario; se entregarán comandos reproducibles.
- No se marcará paridad total con frameworks externos; se publicará una matriz verificable de capacidades compatibles.
- La API pública objetivo es C++; bindings Python y wheels quedan fuera del alcance actual.

## Estado de implementación

### 1. Tensor Engine — base implementada

Incluye tensores, formas, strides, vistas, slicing, reshape, transpose, swapaxes, moveaxis, broadcasting, promoción de tipos, validación de memoria, materialización contigua y acceso a punteros solo para tensores contiguos.

Pendiente: completar contratos y cobertura de dtypes/promoción/overflow, precisión mixta, indexación avanzada si se requiere, iteración eficiente y auditoría más extensa de memoria y aliasing.

### 2. Operaciones numéricas y álgebra lineal — base implementada

Incluye operaciones elementales, reducciones, matmul vectorial/matricial y batched con broadcasting. Existe un fast path CPU para matrices 2D contiguas y un benchmark reproducible.

Pendiente: operaciones adicionales requeridas por modelos, kernels SIMD/bloqueados, BLAS/LAPACK opcional, mediciones en hardware objetivo y referencias numéricas más amplias.

### 3. Autograd — primera implementación funcional

Incluye grafo reverse-mode, acumulación de gradientes, broadcasting backward, reshape/transpose/contiguous, operaciones elementales, reducciones, matmul, activaciones, softmax/log-softmax, LayerNorm, RMSNorm, RoPE y scaled dot-product attention con gradientes de Q/K/V.

Pendiente: ampliar cobertura según los kernels del motor, control de memoria del grafo y gradcheck exhaustivo.

### 4. Neural network primitives — base implementada

Incluye ReLU, sigmoid, tanh, GELU, SiLU, softmax, log-softmax, LayerNorm, RMSNorm, atención escalada, máscara causal y RoPE.

Los módulos existentes incluyen Linear, Embedding, LoRALinear, MultiHeadAttention, TransformerBlock y DecoderModel.

Pendiente: módulos/arquitecturas requeridos por el modelo objetivo, dropout, inicializadores configurables y pruebas de compatibilidad con pesos reales.

### 5. Training — primera ruta funcional

Incluye MSE, BCE with logits, Cross Entropy, SGD, Momentum, Adam, AdamW, clipping de norma, StepLR, TensorDataset y rutas de entrenamiento de prueba.

Los optimizadores disponen de snapshots de estado en memoria. Los checkpoints binarios actuales guardan parámetros del modelo.

Pendiente: persistir y restaurar el estado completo del entrenamiento, DataLoader/samplers más completos, mixed precision, entrenamiento representativo y validación de LoRA end-to-end.

### 6. Inference runtime — prototipo funcional

Incluye DecoderModel con embedding, TransformerBlock, proyección de logits y generación incremental con KVCache. El muestreo admite greedy, temperature, top-k, top-p y repetition penalty.

Pendiente: tokenizer, loaders externos, configuración y mapeo de pesos, gestión robusta de contexto, batching y evaluación con modelos reales.

### 7. Modelos y formatos — no implementados para modelos externos

No se identificó un tokenizer ni loaders GGUF/Safetensors en el código inspeccionado. Tampoco se identificó un mapeador de arquitectura y nombres de pesos para cargar directamente modelos preentrenados externos.

Estos son requisitos para inferencia práctica de modelos externos; se implementarán después de elegir un modelo objetivo y verificar su arquitectura, tokenizer, formato, tipos numéricos y archivos reales.

### 8. Backends y rendimiento — inicial

CPU es el backend disponible. Hay un fast path de matmul 2D y un benchmark reproducible separado.

Pendiente: SIMD, paralelismo, asignación optimizada y backend GPU.

## Criterios globales de aceptación

- Referencias numéricas independientes con tolerancias explícitas.
- Pruebas de límites, tensores vacíos, escalares, vistas no contiguas y errores.
- ASan/UBSan y regresión completa; TSan cuando exista concurrencia implementada.
- Gradientes contrastados con diferencias finitas.
- Entrenamiento reproducible con pérdida decreciente y recuperación del estado completo.
- Inferencia reproducible frente a referencia para cada formato/modelo declarado compatible.
- Pruebas end-to-end desde archivos del modelo y texto de entrada hasta tokens de salida.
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
