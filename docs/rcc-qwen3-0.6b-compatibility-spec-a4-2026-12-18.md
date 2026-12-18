# RCC-PY2CPP-001 — A4: Especificación de compatibilidad Qwen3-0.6B

**Proyecto:** RCC Numeric  
**Repositorio:** `xzt-labs/rcc_numeric`  
**Rama:** `codex/rcc-ai-engine-core-migration-2026-12-17`  
**Estado:** especificación inicial; no implica compatibilidad implementada.  
**Alcance:** inferencia de texto decoder-only en C++17, primero CPU.

## 1. Decisión y modelo de referencia

Primera arquitectura industrial de referencia: **Qwen3 dense**, variante **Qwen/Qwen3-0.6B** (checkpoint conversacional/instruct; no usar Qwen3-0.6B-Base como sustituto).

- Repositorio oficial: https://huggingface.co/Qwen/Qwen3-0.6B
- Revisión de referencia inspeccionada: `c1899de289a04d12100db370d81485cdf75e47ca`
- Licencia declarada: Apache-2.0.
- Arquitectura declarada: `Qwen3ForCausalLM`.
- Formato de pesos de referencia: Safetensors, BF16.
- Formato de despliegue prioritario para el runtime CPU: GGUF Q8_0 oficial, sin cuantización agresiva.
- Repositorio GGUF oficial: https://huggingface.co/Qwen/Qwen3-0.6B-GGUF
- La revisión exacta y SHA-256 del archivo GGUF se deben fijar antes de declarar una build reproducible. No se aceptarán archivos de terceros como referencia canónica.

La revisión del checkpoint Safetensors es el oráculo numérico de alta precisión. GGUF Q8_0 es el artefacto de inferencia optimizado. Las diferencias de logits por cuantización se medirán; no se exigirán logits bit a bit idénticos entre ambos formatos.

## 2. Configuración arquitectónica fijada

Valores observados en el `config.json` oficial de la revisión indicada:

| Parámetro | Valor |
|---|---:|
| model_type | `qwen3` |
| architectures | `Qwen3ForCausalLM` |
| vocab_size | 151936 |
| hidden_size | 1024 |
| intermediate_size | 3072 |
| num_hidden_layers | 28 |
| num_attention_heads | 16 |
| num_key_value_heads | 8 |
| head_dim | 128 |
| hidden_act | `silu` |
| rms_norm_eps | 1e-6 |
| rope_theta | 1000000 |
| max_position_embeddings | 40960 |
| tie_word_embeddings | true |
| attention_bias | false |
| use_cache | true |
| bos_token_id | 151643 |
| eos_token_id | 151645 |
| torch_dtype | `bfloat16` |

### Política de contexto

La ficha oficial de Qwen3-0.6B-GGUF anuncia 32 768 tokens de contexto, mientras que el `config.json` del checkpoint declara `max_position_embeddings=40960`. No se debe convertir esta discrepancia en una suposición del runtime.

- Límite inicial público de RCC: **32 768 tokens**, sujeto a pruebas.
- 40 960 se mantiene como límite declarado por la configuración, no como capacidad validada.
- La política de posiciones, RoPE y el límite efectivo deberán contrastarse con la implementación de referencia y con secuencias de prueba en los extremos.

## 3. Tokenizer y formato de conversación

Archivos de referencia del checkpoint:

- `tokenizer.json`
- `tokenizer_config.json`
- `vocab.json`
- `merges.txt`
- `config.json`
- `generation_config.json`

Datos observados en `tokenizer_config.json`:

- `tokenizer_class=Qwen2Tokenizer`.
- No añade BOS automáticamente (`add_bos_token=false`).
- EOS de conversación: `<|im_end|>`, ID 151645.
- Token de relleno: `<|endoftext|>`, ID 151643.
- Inicio de mensaje: `<|im_start|>`, ID 151644.
- Tokens de razonamiento: `<think>` ID 151667 y `</think>` ID 151668.
- La plantilla oficial incluye reglas para mensajes system/user/assistant, turnos, razonamiento y llamadas a herramientas.

Contrato obligatorio:

1. Tokenizar texto UTF-8 a IDs sin insertar BOS de forma implícita.
2. Reconocer los tokens especiales como unidades indivisibles según los metadatos oficiales.
3. Decodificar IDs conservando el comportamiento de limpieza y reemplazo de errores declarado por el tokenizer.
4. Implementar el chat template como componente separado del tokenizer.
5. Soportar primero conversaciones system/user/assistant y generación normal.
6. Añadir tool calls, múltiples respuestas y modos thinking/non-thinking después de verificar el caso básico.
7. No codificar manualmente una plantilla simplificada como si fuera la plantilla oficial completa.

Los IDs anteriores son invariantes de prueba para esta revisión del tokenizer, no constantes universales de todos los modelos Qwen.

## 4. Grafo de inferencia requerido

Por cada token de entrada, el modelo debe ejecutar el siguiente flujo lógico:

1. Embedding de token.
2. Para cada una de las 28 capas:
   - RMSNorm de entrada.
   - Proyecciones Q, K y V.
   - RMSNorm independiente de Q y K por cabeza (`q_norm` y `k_norm`) sobre dimensión 128.
   - RoPE sobre Q y K, con posición correcta.
   - GQA: 16 cabezas Q atendidas por 8 cabezas KV (2 cabezas Q por grupo KV).
   - Atención causal escalada.
   - Proyección de salida y conexión residual.
   - RMSNorm posterior.
   - MLP SwiGLU: proyecciones gate/up, SiLU y proyección down.
   - Conexión residual.
3. RMSNorm final.
4. Proyección al vocabulario (LM head; validar el uso compartido de embeddings por `tie_word_embeddings=true`).
5. Logits.
6. Sampling / selección de token.
7. Actualización incremental de KV cache y condición de parada.

Qwen3 aplica `q_norm` y `k_norm` después de proyectar y reordenar Q/K por cabeza, y antes de RoPE. Estas dos normalizaciones son específicas del modelo y no se sustituyen por las dos RMSNorm del bloque.

La implementación debe derivarse de los pesos y de la configuración reales; no inferir dimensiones de matrices únicamente a partir de nombres supuestos.

## 5. Reutilización RCC: decisión inicial

| Capacidad RCC existente | Decisión para Qwen3 |
|---|---|
| `Tensor<T>`, shape, strides y vistas | Conservar. Añadir soporte de dtype solo cuando el loader/kernel lo requiera. |
| Operaciones elementwise y broadcasting | Conservar; validar casos exactos usados por el grafo. |
| Matmul | Conservar como ruta de referencia; optimizar después de tener paridad numérica. |
| SiLU | Reutilizar; verificar estabilidad y tolerancia. |
| RMSNorm | Reutilizar como base; contrastar epsilon, acumulación y orden numérico. |
| RoPE | Reutilizar como base; verificar variante, theta, posiciones y layout exactos. |
| Scaled dot-product attention | Reutilizar solo tras verificar GQA y máscara causal. La API actual no demuestra por sí sola soporte GQA. |
| Linear / Embedding / TransformerBlock / DecoderModel | Inspeccionar y adaptar; no asumir que el decoder genérico implementa el mapeo Qwen3. |
| KVCache | Reutilizar como base; extender para layout real, GQA, posiciones y decode incremental. |
| Sampling | Reutilizar; comprobar EOS, top-k/top-p, temperatura y penalización. |
| Checkpoint RCCN/RCC | No confundir con Safetensors o GGUF. Implementar lectores externos separados. |
| Autograd / optimizadores / entrenamiento | Fuera del primer hito de inferencia. Se validarán después; no bloquear el loader/runtime inicial. |

## 6. Tipos numéricos y loaders

El Tensor actual admite float32, float64, int32 e int64. El checkpoint fuente declara BF16 y el formato de inferencia seleccionado es GGUF Q8_0.

Orden de trabajo propuesto:

1. Definir una representación interna de pesos para inferencia, inicialmente float32.
2. Implementar conversión BF16 → float32 con pruebas de valores normales, subnormales, ceros, infinitos y NaN; preservar el redondeo de BF16.
3. Implementar lector GGUF robusto: cabecera, versión, metadatos, dimensiones, alineación, offsets, tipos y límites de seguridad.
4. Añadir decodificación Q8_0 y los tipos adicionales que el archivo oficial realmente contenga.
5. Mapear nombres de tensores GGUF al grafo Qwen3 mediante una tabla explícita y validada.
6. Rechazar tipos, dimensiones, claves o arquitecturas desconocidas; no continuar con pesos parcialmente cargados.
7. Mantener Safetensors como formato de referencia/validación y como segundo loader externo, sin mezclar su contrato con GGUF.

No se añadirá una dependencia de runtime ni un parser JSON improvisado sin evaluar primero las opciones existentes, la licencia, el tamaño y la superficie de seguridad.

## 7. Hitos y criterios de aceptación

### A4.1 — Manifiesto reproducible del modelo
- Fijar repositorios, revisiones, nombres de archivos, tamaños y SHA-256.
- Extraer config, tokenizer, chat template y metadatos GGUF.
- Registrar licencias y procedencia.
- Resultado: manifiesto versionado, sin pesos dentro del repositorio Git.

### A4.2 — Tokenizer diferencial
- Casos ASCII, español con acentos, Unicode, espacios, saltos de línea, puntuación y texto mixto.
- Casos de tokens especiales y cadenas que se parecen a tokens especiales.
- Comparar IDs y decode contra el tokenizer oficial.
- Criterio: igualdad exacta de IDs y texto decodificado para los fixtures acordados.

### A4.3 — Loader y mapeo de pesos
- Validar cabecera, metadatos, offsets, alineación, límites, tipos y dimensiones.
- Verificar todos los tensores esperados, ausencia de duplicados y ausencia de tensores requeridos faltantes.
- Comparar muestras de pesos descomprimidos contra el checkpoint de referencia.
- Fallar cerrado ante archivos truncados, corruptos o incompatibles.

### A4.4 — Primitivas numéricas Qwen3
- RMSNorm del bloque y RMSNorm por cabeza de Q/K, RoPE, GQA, causal attention, SwiGLU y proyecciones.
- Fixtures de entrada/salida y gradientes no requeridos para la ruta de inferencia.
- Comparación por tolerancias explícitas, por dtype y por formato.

### A4.5 — Prefill y decode
- Prefill de una secuencia, KV cache, decode token a token y reset de contexto.
- Comparar logits en posiciones seleccionadas con la referencia.
- Verificar que el decode incremental coincide con el prefill completo dentro de tolerancia.

### A4.6 — Generación de texto
- Greedy determinista primero; después sampling.
- EOS, máximo de tokens, contexto agotado y entradas vacías.
- Comparar secuencias de tokens con el backend de referencia cuando el modo de generación sea equivalente.

### A4.7 — Validación de rendimiento y memoria CPU
- Medir tiempo de carga, prefill, tokens/s, pico de RAM y tamaño de KV cache.
- No fijar objetivos de rendimiento antes de tener mediciones reproducibles en el hardware de referencia.
- Separar resultados de corrección de resultados de rendimiento.

## 8. Estrategia de pruebas diferenciales

Python/Transformers se usará únicamente como oráculo de desarrollo para generar fixtures. El runtime final de RCC será C++.

Los fixtures deben registrar:
- revisión exacta del modelo y tokenizer;
- versión del entorno de referencia;
- prompt y token IDs;
- posiciones y máscaras;
- tensores intermedios seleccionados;
- logits y top-k de referencia;
- dtype, forma y tolerancia;
- semilla y configuración de generación.

No usar una única comparación de texto generado como prueba suficiente. Primero validar token IDs, pesos, tensores intermedios y logits; luego generación completa.

## 9. Fuera de alcance del primer hito

- Entrenamiento o fine-tuning completo.
- GPU, CUDA, Vulkan, Metal o backends distribuidos.
- Modelos MoE, multimodales o arquitecturas híbridas.
- Qwen3.5.
- Compatibilidad universal con todos los modelos Hugging Face.
- Todas las variantes GGUF y cuantizaciones.
- Compatibilidad Llama 3.1 (será una segunda arquitectura de contraste).

## 10. Riesgos y decisiones pendientes de evidencia

- Discrepancia entre contexto anunciado y `max_position_embeddings`.
- Diferencias numéricas BF16, Q8_0 y float32.
- Convenciones exactas de RoPE, RMSNorm Q/K, layout de Q/K/V y mapeo de nombres de pesos.
- Tokenizer JSON y plantilla Jinja: requieren equivalencia real, no aproximación textual.
- Memoria y rendimiento de una implementación CPU en el hardware objetivo.
- La existencia de primitivas RCC no demuestra que estén conectadas con el orden correcto ni que sus formas coincidan con los pesos.

**Regla de cierre:** Qwen3-0.6B solo se declarará compatible cuando pase la carga completa, tokenizer diferencial, comparación de pesos/tensores/logits, prefill, decode incremental y generación. La presencia de clases o la compilación aislada no constituyen compatibilidad.
