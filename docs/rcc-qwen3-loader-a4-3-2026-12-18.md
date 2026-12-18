# RCC-PY2CPP-001 — A4.3: lector Safetensors y mapa Qwen3-0.6B

**Estado A4.3:** pruebas sintéticas, ASan/UBSan, configuración oficial y cabecera real validadas localmente (311 tensores: 310 requeridos + 1 opcional). La comprobación selectiva BF16 A4.3-S también está cerrada: 8 tensores × 16 valores, 128/128 coincidencias bit a bit. Esto no equivale a carga completa ni inferencia.  
**Modelo:** Qwen/Qwen3-0.6B  
**Revisión fijada:** \`c1899de289a04d12100db370d81485cdf75e47ca\`  
**Runtime:** C++17; sin Python, Transformers ni PyTorch.

## 1. Alcance de esta entrega

A4.3 se divide para evitar confundir la inspección del archivo con la carga completa del modelo:

1. Parsear de forma estricta JSON de configuración y cabecera.
2. Inspeccionar metadatos Safetensors y validar el área binaria.
3. Leer tensores BF16/F32 y convertirlos a \`float\` cuando se solicita.
4. Leer y validar la configuración Qwen3.
5. Generar un mapa explícito de los tensores requeridos y contrastar nombres, formas y dtype.

Esta entrega **no** construye todavía el grafo de inferencia, no asigna todos los pesos a objetos \`Tensor\` del modelo y no implementa GGUF. Tampoco decodifica F16 ni cuantizaciones.

## 2. JSON

\`include/rcc/json.hpp\` aporta un parser C++17 pequeño, sin dependencias externas:

- Objetos, arrays, strings, booleanos, null, enteros y números decimales.
- Detección de claves duplicadas.
- Validación de UTF-8 canónico, escapes y pares sustitutos.
- Rechazo de caracteres de control, números mal formados, datos sobrantes y profundidad excesiva.
- Acceso tipado; los tipos incorrectos producen error en vez de coerciones silenciosas.

El parser conserva enteros dentro de \`int64_t\`; los enteros fuera de ese rango no se aceptan como enteros exactos.

## 3. Contrato Safetensors implementado

\`include/rcc/safetensors.hpp\`:

- Lee el prefijo de 8 bytes como longitud little-endian del header.
- Limita el header (100 000 000 bytes por defecto) antes de reservar memoria.
- Comprueba que el header cabe dentro del archivo y que comienza con \`{\`.
- Acepta padding final de espacios.
- Valida \`__metadata__\` como mapa de strings.
- Valida nombre, dtype, shape y \`data_offsets\` de cada tensor.
- Calcula el tamaño esperado a partir de shape y dtype con comprobación de overflow.
- Rechaza offsets invertidos, fuera de rango, solapamientos, huecos, bytes no indexados y campos de descriptor desconocidos.
- Rechaza claves JSON duplicadas y dtypes no soportados.
- Comprueba que todo el byte-buffer queda indexado exactamente.

Dtypes reconocidos en el descriptor: \`F64\`, \`F32\`, \`F16\`, \`BF16\`, \`I64\`, \`I32\`, \`I16\`, \`I8\`, \`U8\` y \`BOOL\`. El lector numérico inicial \`read_f32\` convierte únicamente \`BF16\` y \`F32\`; los demás dtypes se inspeccionan, pero no se convierten.

La lectura es por nombre y con límite explícito de elementos. No se mapea el archivo entero a RAM.

## 4. Configuración y mapeo Qwen3

\`include/rcc/qwen3_config.hpp\` lee los campos arquitectónicos requeridos de \`config.json\`, deriva \`head_dim = hidden_size / num_attention_heads\` y valida:

- \`model_type=qwen3\`, \`architectures=["Qwen3ForCausalLM"]\` y \`torch_dtype=bfloat16\`.
- Dimensiones positivas y divisibilidad compatible con GQA.
- IDs BOS/EOS dentro del vocabulario.
- \`rms_norm_eps\`, \`rope_theta\`, \`tie_word_embeddings\`, \`attention_bias\` y \`use_cache\` contra el contrato fijado.

La tabla de pesos deriva las formas a partir de la configuración, no de constantes dispersas. Para la configuración Qwen3-0.6B fijada, se esperan **310 tensores requeridos**:

- \`model.embed_tokens.weight\`
- 11 tensores por capa en \`model.layers.{i}\`: dos normalizaciones de bloque, Q/K/V/O, q_norm/k_norm y gate/up/down.
- \`model.norm.weight\`

\`lm_head.weight\` se acepta como tensor opcional con forma \`[vocab_size, hidden_size]\`, porque el checkpoint declara embeddings compartidos. Si aparece, debe ser BF16 y tener la forma correcta. La comprobación de igualdad elemento a elemento entre LM head y embedding, si ambos están serializados, queda pendiente.

El validador falla si falta un tensor requerido, si la forma o dtype no coincide, o si aparece un nombre inesperado. No carga parcialmente.

## 5. Pruebas

Nueva suite: \`tests/test_qwen3_safetensors.cpp\`, registrada en CMake, \`tests/run_all.sh\` y \`tests/run_sanitizers.sh\`.

Fixtures sintéticos cubren:

- BF16 → float32 y lectura F32 little-endian.
- Tensor escalar y vector.
- Límite de elementos.
- Prefijo/header truncado.
- Shape incompatible con bytes.
- Rangos solapados y huecos.
- Claves JSON duplicadas y UTF-8 inválido.
- Dtype y campos de descriptor desconocidos.
- Metadatos no-string.
- Configuración sintética Qwen3 con `head_dim` explícito distinto de `hidden_size / heads`, límites de seguridad y formas Q/K/MLP.
- Modo CLI para validar el `config.json` oficial sin descargar los pesos.
- Rechazo de arquitectura incorrecta.

La suite permite validar el contrato sintético, el config oficial y, más adelante, el checkpoint real:

```bash
g++ -std=c++17 -Wall -Wextra -Wpedantic -I include \
  tests/test_qwen3_safetensors.cpp -o /tmp/test_qwen3_safetensors

# Fixtures sintéticos del parser y del mapa
/tmp/test_qwen3_safetensors

# Descargar solo config.json (726 bytes) de la revisión fijada
mkdir -p models/qwen3-0.6b/artifacts
curl -L --fail -o models/qwen3-0.6b/artifacts/config.json \
  https://huggingface.co/Qwen/Qwen3-0.6B/resolve/c1899de289a04d12100db370d81485cdf75e47ca/config.json

# Validar la configuración real y derivar el mapa esperado
/tmp/test_qwen3_safetensors models/qwen3-0.6b/artifacts/config.json

# Cuando se descargue y verifique el checkpoint completo:
# /tmp/test_qwen3_safetensors config.json model.safetensors
```

La validación de `config.json` no requiere descargar los pesos. La modalidad con ambos archivos valida los 310 tensores requeridos contra el header del checkpoint de 1,5 GB; lee únicamente metadatos y no carga todos los pesos en memoria. El archivo de pesos se descargará solo cuando la configuración y las pruebas sintéticas estén cerradas, y deberá verificarse por el manifiesto A4.1.
## 6. Criterios y límites

- [x] Parser JSON estricto y sin dependencia externa.
- [x] Lector de cabecera Safetensors con límites de seguridad.
- [x] Validación de offsets, bytes, shape y dtype.
- [x] Conversión BF16/F32 a float32 por tensor.
- [x] Parser y validación de configuración Qwen3.
- [x] Mapa explícito de nombres y formas de tensores Qwen3.
- [x] Suite sintética y modalidad de inspección del checkpoint real.
- [x] Compilación GCC/Clang y CMake en CI (verificar el último commit después de esta corrección).
- [x] Suites locales y ASan/UBSan (resultado comunicado por el usuario).
- [x] Inspección satisfactoria del header real de Qwen3-0.6B (usuario: 311 descriptores, 310 requeridos y 1 opcional).
- [x] Validación de los 310 tensores contra el checkpoint real (nombres, formas y dtype).
- [ ] Comparación de muestras BF16 decodificadas contra el oráculo oficial.
- [ ] Igualdad de pesos si \`lm_head.weight\` aparece junto al embedding.
- [ ] Carga transaccional de todos los pesos al almacenamiento del modelo.

A4.3 queda validada en su alcance estructural: configuración oficial, 310 tensores requeridos y cabecera real. La comparación de muestras BF16 pertenece a A4.4 y sigue pendiente de ejecución. La igualdad de embeddings compartidos y la carga transaccional completa quedan para fases posteriores. El lector es todavía un componente de desarrollo; no constituye una ruta de inferencia completa.

## 7. Referencia de formato

La estructura binaria sigue la especificación oficial: prefijo little-endian de 8 bytes, JSON UTF-8, offsets relativos al inicio del byte-buffer y cobertura íntegra del buffer. Véase la documentación y el esquema oficial de Safetensors.

## 8. A4.3-S — lectura selectiva de muestras BF16

A4.3-S separa la lectura de datos reales de la inspección del header:

- `SafeTensorFile::read_f32_slice(name, offset, count)` lee un rango contiguo sin materializar el tensor completo y aplica límites de elementos y offsets.
- `scripts/fetch_qwen3_tensor_samples.py` solicita por HTTP Range el header oficial y pequeñas regiones de ocho tensores representativos de la revisión fijada. Rechaza respuestas que no sean HTTP 206 o cuyo Content-Range no coincida exactamente.
- El archivo resultante es disperso: conserva el header completo y los bytes descargados en sus offsets originales; las demás regiones son huecos y **no representan pesos**.
- El script genera un JSON de referencia independiente con los bits F32 esperados, obtenidos expandiendo cada palabra BF16 little-endian.
- El modo `--probe` del test C++ lee únicamente las 16 primeras muestras de cada tensor seleccionado e imprime sus bits F32 para comparación exacta.

Comandos después de sincronizar la rama:

```bash
python3 scripts/fetch_qwen3_tensor_samples.py

g++ -std=c++17 -Wall -Wextra -Wpedantic -I include \
  tests/test_qwen3_safetensors.cpp -o /tmp/test_qwen3_safetensors

/tmp/test_qwen3_safetensors \
  models/qwen3-0.6b/artifacts/config.json \
  /tmp/qwen3-0.6b-bf16-samples.safetensors --probe
```

Ejecutar el comparador automático:

```bash
python3 scripts/verify_qwen3_tensor_samples.py \
  --binary /tmp/test_qwen3_safetensors \
  --config models/qwen3-0.6b/artifacts/config.json \
  --samples /tmp/qwen3-0.6b-bf16-samples.safetensors
```

El comparador exige igualdad bit a bit entre la salida C++ y el JSON de referencia generado desde las palabras BF16 descargadas. Esto valida únicamente las 16 primeras posiciones de ocho tensores; no prueba todavía la carga completa, la inferencia ni todas las posiciones de los tensores.

### Criterios de aceptación A4.3-S

- [x] Lectura por segmentos con límites de rango y memoria.
- [x] Descarga selectiva fijada a la revisión oficial, con comprobación HTTP Range/Content-Range.
- [x] Referencia independiente de bits F32 generada desde palabras BF16.
- [x] Comparador automatizado bit a bit entre el probe C++ y la referencia.
- [x] Compilación local GCC del probe y ejecución local de ASan/UBSan (resultado comunicado por el usuario).
- [x] Comparación real: 8/8 tensores, 16 valores cada uno, 128/128 bits F32 idénticos a la referencia BF16.

La suite local `tests/run_all.sh` no queda marcada aquí: el resultado de esa ejecución no ha sido aportado. La CI de GitHub del commit de cierre anterior sí completó correctamente ambos workflows.
