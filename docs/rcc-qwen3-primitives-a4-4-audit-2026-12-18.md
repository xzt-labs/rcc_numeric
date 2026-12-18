# RCC — Auditoría de primitivas matemáticas para Qwen3-0.6B (A4.4)

**Rama:** `codex/rcc-ai-engine-core-migration-2026-12-17`  
**Fecha:** 2026-12-18  
**Estado:** auditoría estática inicial; no declara equivalencia numérica ni compatibilidad Qwen3.

## Objetivo

Determinar qué primitivas existentes en RCC pueden reutilizarse para el grafo Qwen3-0.6B y qué contratos faltan. La regla es adaptar lo existente, no duplicarlo ni asumir que una API genérica ya implementa las convenciones específicas del modelo.

## Inventario existente

| Necesidad Qwen3 | RCC existente | Evaluación |
|---|---|---|
| Proyecciones lineales | `Linear<T>`, `matmul`, suma/broadcast | Reutilizable como base. Revisar layout y dimensiones independientes de Q/K/V/O. |
| Embeddings | `Embedding<T>` | Existe. Validar carga de pesos, padding/índices y orientación frente al checkpoint. |
| RMSNorm de bloque | `rms_norm` | Existe para la última dimensión y gamma vectorial. Falta comparación diferencial con epsilon y acumulación HF. |
| RMSNorm de Q/K por cabeza | `rms_norm` | Primitiva base reutilizable. No existe integración Qwen3 en el bloque de atención; verificar layout y aplicación antes de RoPE. |
| RoPE | `apply_rope` | Existe para pares adyacentes, theta configurable y posiciones explícitas. No asumir equivalencia con Qwen3: contrastar convención de rotación, frecuencias, layout y posiciones con el oráculo. |
| Atención causal | `scaled_dot_product_attention` | Existe para tensores con batch broadcasting y máscara causal. Su forma actual no incorpora el mapeo de cabezas Q frente a cabezas KV de GQA. |
| GQA | No hay contrato dedicado localizado | Falta: Qwen3 usa 16 cabezas Q y 8 cabezas KV. Añadir soporte explícito y pruebas de agrupación; no expandir K/V silenciosamente sin contrato de memoria. |
| SwiGLU / MLP | `silu`, `Linear<T>`, operaciones elementwise y `matmul` | Primitivas existentes. Falta ensamblaje gate/up/down con formas y orden Qwen3. |
| Proyección final / logits | `Linear<T>`, `matmul` | Base existente. Validar embedding compartido y orientación de LM head. |
| KV cache | `KVCache<T>` en módulos | Existe para la atención genérica. Falta verificar layout GQA, posiciones y equivalencia incremental específica Qwen3. |

## A4.4.1 — Primera entrega de fixtures

Se añadieron:
- `tests/fixtures/qwen3_math_reference.json`: un caso RMSNorm y tres casos RoPE split-half (posición cero, uno y una posición no contigua).
- `scripts/verify_qwen3_math_fixtures.py`: verificación reproducible con ecuaciones escalares Python independientes.
- `tests/test_qwen3_math_fixtures.cpp`: compara la primitiva RCC RMSNorm con el fixture; carga los casos RoPE, y ejecuta la nueva primitiva C++ `apply_rope_split_half`.

**Límite de procedencia:** los valores se calculan con ecuaciones escalares Python en binary64. El archivo identifica la revisión Qwen3 fijada como objetivo, pero declara expresamente que todavía no son exportaciones de Hugging Face Transformers. No se presentan como oráculo HF ni como prueba de paridad. Antes de cerrar A4.4.1 completa, falta generar/contrastar fixtures con la implementación HF fijada y registrar su versión exacta.

## Hallazgos de compatibilidad que bloquean reutilización directa

1. **Dimensiones de proyección distintas.** En Qwen3-0.6B, `hidden_size=1024`, `num_attention_heads=16`, `num_key_value_heads=8` y `head_dim=128`. Por tanto, Q proyecta a 2048 elementos y K/V a 1024; la clase genérica `MultiHeadAttention` actual usa proyecciones simétricas de embedding a embedding y no representa este contrato.
2. **GQA no está implementado en la atención actual.** La función calcula cada Q contra una dimensión batch/broadcast común de K/V; no asigna dos cabezas Q a cada cabeza KV.
3. **q_norm/k_norm deben estar en el lugar correcto.** Qwen3 normaliza Q y K por cabeza después de proyectar/reordenar y antes de RoPE. No son las RMSNorm de entrada/post-attention del bloque.
4. **RoPE presenta una diferencia de convención conocida.** La implementación RCC actual rota pares de coordenadas adyacentes. La implementación de referencia Transformers para Qwen3 aplica `rotate_half`: divide la última dimensión en dos mitades y rota entre ambas. Por tanto, `apply_rope` no se puede reutilizar directamente para Qwen3; hay que añadir una variante explícita split-half o generalizar la convención sin cambiar el comportamiento existente. La nueva ruta debe compararse con fixtures oficiales.
5. **La atención causal de prefill y decode no puede inferirse solo de un booleano.** La alineación de posiciones en ventanas de cache y el offset de posición deben quedar explícitos y probarse.
6. **Precisión y acumulación.** El loader convierte BF16 a F32; las operaciones actuales trabajan con float/double. Deben fijarse tolerancias y puntos de acumulación contra fixtures HF antes de afirmar paridad.

## Orden de implementación propuesto

### A4.4.1 — Fixtures de referencia

Generar con la revisión oficial fijada fixtures pequeños y deterministas para:
- RMSNorm de bloque y Q/K con gamma y epsilon reales.
- RoPE para posiciones 0, 1, posiciones no contiguas y dimensiones 128.
- GQA con 16 cabezas Q, 8 cabezas KV y secuencias pequeñas.
- Atención causal y no causal, incluidos prefill y un paso incremental.
- SwiGLU (SiLU(gate) × up) y proyección down.
- Formas, dtype, tensores intermedios y tolerancias documentadas.

Los fixtures deben identificar revisión, versiones del oráculo, dtype, shape y configuración. Los resultados esperados no se generarán desde RCC.

### A4.4.2 — Adaptar primitivas existentes

1. Añadir RoPE split-half compatible con Qwen3, conservando la variante por pares adyacentes existente y probando ambas para evitar regresiones.
2. Añadir una operación/contrato GQA explícito sobre las cabezas, con validación estricta de dimensiones.
3. Reutilizar RMSNorm para q_norm/k_norm y añadir pruebas de integración de orden.
4. Construir el bloque de atención Qwen3 con proyecciones Q/K/V independientes y dimensiones correctas.
5. Ensamblar SwiGLU y la proyección de salida.
6. Añadir pruebas diferenciales por primitiva antes de conectar el decoder completo.

### A4.4.3 — Criterios de aceptación

- Fixtures independientes y reproducibles.
- Igualdad exacta para formas, posiciones y selección de cabezas.
- Tolerancias absolutas/relativas declaradas para salidas flotantes.
- Casos límite: secuencia vacía, dimensiones inválidas, NaN/Inf, posiciones grandes y máscara causal.
- Suites existentes y ASan/UBSan sin regresiones.
- Ninguna declaración de inferencia Qwen3 hasta validar prefill, cache y logits.

## No incluido todavía

No se implementa en esta auditoría un kernel nuevo, GQA, un decoder Qwen3, KV cache especializada ni una ruta de inferencia. Primero se deben generar y revisar los fixtures independientes. Esta separación evita codificar una convención matemática incorrecta sobre primitivas que ya existen.
