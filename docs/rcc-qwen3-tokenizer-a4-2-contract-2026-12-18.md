# RCC-PY2CPP-001 — A4.2: contrato y oráculo del tokenizer Qwen3-0.6B

**Estado:** núcleo C++ y harness diferencial incorporados; el usuario ejecutó el oráculo oficial local y reportó 54/54 casos correctos, 0 fallos.  
**Modelo:** Qwen/Qwen3-0.6B  
**Revisión del modelo/tokenizer:** c1899de289a04d12100db370d81485cdf75e47ca  
**Runtime objetivo:** C++17, sin dependencia de Python.

## 1. Inspección de RCC

En la rama inspeccionada no hay header, módulo ni suite de pruebas de tokenizer. El proyecto sí tiene Tensor, operaciones, módulos y sampling, pero ninguno sustituye la conversión UTF-8 ↔ token IDs. No se reutiliza un tokenizer inexistente ni se acopla esta funcionalidad a Tensor.

El tokenizer será un subsistema independiente de la inferencia. El chat template también será independiente: en A4.2 se valida tokenización de texto y tokens especiales, no la construcción completa de conversaciones.

## 2. Contrato de referencia que debe reproducirse

La implementación de referencia Qwen2Tokenizer declara:

- Normalización Unicode **NFC**.
- Pretokenización con el patrón Unicode específico de Qwen2:
  (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
- BPE sobre representación byte-level reversible.
- Decodificación byte-level y conversión final a UTF-8 con política de errores de reemplazo.
- Los 26 AddedToken de Qwen3 se reconocen como unidades indivisibles antes de normalizar/pretokenizar. En tokenizer_config, 14 llevan special=true y 12 special=false; todos son atómicos, pero skip_special_tokens solo omite los 14 marcados como especiales.
- Los tokens añadidos se conservan literalmente durante decode; no se deben pasar por el decodificador ByteLevel.
- Los flags normalized, lstrip, rstrip y single_word son false para los AddedToken fijados. La implementación rechaza flags distintos en vez de simularlos incorrectamente.
- No insertar BOS implícitamente: add_bos_token=false en la configuración fijada.
- No añadir espacios al inicio de forma implícita: el valor por defecto de Qwen2Tokenizer es add_prefix_space=false.

**Importante:** el patrón anterior procede de la implementación de referencia Qwen2Tokenizer. Antes de cerrar la paridad se contrastará también la configuración serializada exacta del tokenizer.json fijado. Si el pipeline serializado difiere, prevalece el artefacto fijado y se documentará la diferencia.

## 3. Arquitectura C++ propuesta

Mantener responsabilidades separadas:

1. **UTF-8 y normalización:** validar secuencias UTF-8 y aplicar NFC con comportamiento definido. No usar una normalización ASCII ni eliminar acentos.
2. **Reconocimiento de tokens especiales:** coincidencia exacta, prioridad y límites según los metadatos del tokenizer.
3. **Pretokenización Unicode:** reproducir las clases Unicode y el orden/semántica de las alternativas del patrón Qwen2.
4. **Byte-level mapping:** transformación reversible de cada byte a su símbolo Unicode de trabajo, sin pérdida de bytes.
5. **BPE:** aplicar merges por rango/orden oficial, no por frecuencia recalculada ni por orden alfabético.
6. **Decodificación:** convertir IDs a símbolos, revertir byte-level mapping y reconstruir UTF-8 con política de reemplazo documentada.

El cargador de vocabulario/merges y la representación del tokenizer no dependen de Tensor. La implementación C++ usa ICU4C (componentes uc e i18n) para NFC, propiedades Unicode y lookahead; std::regex no es sustituto. ICU es una dependencia de compilación/enlace explícita y se propaga a consumidores del paquete CMake. La versión de ICU/Unicode debe registrarse al ejecutar la suite diferencial.

## 4. Casos de referencia

El oráculo Python se ejecutará únicamente durante la generación de fixtures. El runtime C++ no dependerá de Transformers ni de Python.

Matriz mínima:

| Grupo | Entradas representativas | Qué detecta |
|---|---|---|
| ASCII | Hello, Hello world, puntuación | BPE base |
| Espacios | prefijo, espacios repetidos, tabuladores, espacios finales | asociación de espacios y reglas whitespace |
| Español | ¿Qué tal?, acción, pingüino, ñandú | letras acentuadas y Unicode |
| Unicode | NFC y NFD de la misma palabra, CJK, cirílico | normalización y categorías |
| Números | dígitos cortos/largos y mezclas alfanuméricas | segmentación numérica |
| Saltos | LF, CRLF, líneas vacías y finales | alternativas de newline |
| Símbolos | emoji, ZWJ, combinaciones y puntuación | bytes y secuencias multibyte |
| Tokens especiales | <|im_start|>, <|im_end|>, <|endoftext|>, <think> | IDs indivisibles |
| Cadenas parecidas | texto parcial como <|im_start o token con caracteres adicionales | no reconocer falsos tokens |
| Entradas límite | cadena vacía, un byte, UTF-8 inválido si la API lo admite | errores y límites |

Los fixtures registrarán el texto de entrada, IDs exactos, texto decodificado, IDs especiales identificados y metadatos de la versión del oráculo. El generador está en scripts/generate_qwen3_tokenizer_fixtures.py; exige artefactos locales, valida el SHA-256 fijado de tokenizer.json, el tamaño total del vocabulario y los IDs especiales, y no descarga archivos. La comparación primaria de encode será igualdad exacta de IDs; la de decode tendrá en cuenta la política de reemplazo del tokenizer.

Cuando los artefactos estén disponibles localmente, el comando de generación será:

```bash
python3 scripts/generate_qwen3_tokenizer_fixtures.py \\
  --model-dir models/qwen3-0.6b/artifacts
```

El resultado predeterminado se escribe en tests/fixtures/qwen3-0.6b-tokenizer-reference.json. Transformers y Tokenizers son dependencias del entorno de generación de fixtures, no del runtime RCC.

El generador también produce tests/fixtures/qwen3-0.6b-tokenizer-reference.hpp, una representación C++ de los mismos datos (no un segundo oráculo). El harness nativo tests/test_qwen3_tokenizer_differential.cpp compara los IDs y el texto decodificado de cada caso, además de los 26 AddedToken, sus flags y el comportamiento de skip_special_tokens.

Después de generar los fixtures, ejecutar desde la raíz del repositorio:

```sh
sh scripts/run_qwen3_tokenizer_differential.sh
```

El runner compila el harness C++17 contra ICU4C y carga vocab.json/merges.txt locales. Admite una ruta alternativa como primer argumento. Es una prueba local opt-in: los artefactos de modelo no se descargan ni se incluyen en CI. El harness no enlaza Python, Transformers ni Tokenizers.

La paridad diferencial fue ejecutada localmente por el usuario con los artefactos fijados. Resultado comunicado: 54/54 casos correctos y 0 fallos. Este resultado valida los fixtures cubiertos; no demuestra equivalencia para toda entrada Unicode posible.

## 5. API C++ incorporada

El header público es `rcc/tokenizer.hpp` y también se expone desde `rcc/rcc.hpp`. La carga del tokenizer fijado usa los dos archivos de vocabulario/merges y la tabla de 26 AddedToken correspondiente a la revisión:

```cpp
#include "rcc/tokenizer.hpp"

auto tokenizer = rcc::Qwen3Tokenizer::from_qwen3_files(
    "models/qwen3-0.6b/artifacts/vocab.json",
    "models/qwen3-0.6b/artifacts/merges.txt"
);
const auto ids = tokenizer.encode("¿Qué tal?");
const auto text = tokenizer.decode(ids);
```

La matriz de embedding tiene 151936 filas, pero el tokenizer tiene 151643 entradas BPE base + 26 AddedToken = 151669 IDs registrados. Los IDs 151669–151935 no se inventan ni se asignan.

## 6. Criterios de aceptación

- [ ] El manifiesto de A4.1 identifica los archivos exactos usados para crear el oráculo.
- [ ] El generador registra versiones de Python, Transformers y tokenizers.
- [ ] El fixture cubre todos los grupos de la matriz.
- [ ] El C++ reproduce exactamente los IDs del fixture.
- [ ] El C++ reproduce el decode de referencia, incluidos espacios y caracteres Unicode.
- [ ] Se prueban tokens especiales y falsos positivos.
- [ ] Se prueban errores UTF-8 y entradas vacías con un contrato explícito.
- [x] El núcleo C++ inicial, el parser de vocab.json/merges.txt y el test unitario están incorporados.
- [x] El header público se expone desde rcc.hpp; la suite está registrada en CMake y tests/run_all.sh.
- [x] Se modelan por separado los 26 AddedToken y el flag special (14 true, 12 false).
- [x] La suite compila y ejecuta con GCC y Clang.
- [x] GCC estricto, Clang estricto, ASan y UBSan aprobados.
- [x] Instalación/consumo del paquete CMake y compatibilidad de versión aprobados.
- [x] El generador emite una representación C++ de los mismos fixtures y existe un harness nativo para comparar encode/decode y AddedToken.
- [x] Paridad diferencial reportada por el usuario: 54/54 casos correctos y 0 fallos.

**Evidencia CI:** commit `4b716e990a885ad4f50e3ab25c81a294bc14b5d4`, workflow `RCC C++ validation`: los tres jobs terminaron en éxito. El workflow `C++ CI` también aprobó Debug y Release con CTest.

No se declarará compatibilidad por haber implementado BPE o por pasar únicamente ejemplos ASCII. La fase no se cierra hasta comparar contra fixtures generados desde la revisión fijada.

## 7. Dependencias y decisiones aún abiertas

La implementación exacta del pretokenizador requiere Unicode properties y lookahead. Se evaluará una solución portable y con licencia compatible antes de elegir entre dependencia de sistema, componente vendorizado o implementación propia. No se degradará silenciosamente el patrón a regex ASCII.

La normalización NFC y las clases Unicode se resuelven mediante ICU4C. En Ubuntu/Debian: sudo apt-get install libicu-dev pkg-config. El build CMake requiere ICU (uc, i18n); los scripts de pruebas directos usan pkg-config. La versión Unicode de ICU se registrará al cerrar la comparación diferencial.

## 8. Fuentes técnicas

- Qwen2Tokenizer en Transformers: https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen2/tokenization_qwen2.py
- Formato serializado del pipeline Tokenizers: https://huggingface.co/docs/tokenizers/main/en/guides/tokenizer-json
- Artefactos y revisión fijados: docs/rcc-qwen3-0.6b-manifest-a4-1-2026-12-18.md

**Regla:** Python es el oráculo de desarrollo; C++ es el runtime. No se incorpora Python como dependencia de inferencia.
