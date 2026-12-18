# RCC-PY2CPP-001 — A4.1: Manifiesto reproducible Qwen3-0.6B

**Estado:** manifiesto y verificador versionados; los archivos de pesos no se descargan ni se guardan en Git.  
**Rama:** `codex/rcc-ai-engine-core-migration-2026-12-17`  
**Manifiesto de máquina:** `models/manifests/qwen3-0.6b.json`  
**Verificador:** `scripts/verify_model_manifest.py`

## 1. Artefactos fijados

### Checkpoint de referencia BF16

- Repositorio: [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B)
- Revisión inmutable: `c1899de289a04d12100db370d81485cdf75e47ca`
- Arquitectura: `Qwen3ForCausalLM`
- Formato: Safetensors, BF16.
- Uso: referencia de alta precisión, configuración y tokenizer canónicos.
- No sustituir por `Qwen3-0.6B-Base`.

Archivos requeridos:

| Archivo | Bytes | Identidad fijada |
|---|---:|---|
| `LICENSE` | 11 343 | Git blob SHA-1 `6634c8cc3133b3848ec74b9f275acaaa1ea618ab` |
| `LICENSE` | 11 343 | Git blob SHA-1 `6634c8cc3133b3848ec74b9f275acaaa1ea618ab` |
| `config.json` | 726 | Git blob SHA-1 `f5c3703b78ae2a478ae15b247e9f855e0ce2107b` |
| `generation_config.json` | 239 | Git blob SHA-1 `20a8a9156fc8c3f25295ca067f61fdf120d517c5` |
| `merges.txt` | 1 671 853 | Git blob SHA-1 `31349551d90c7606f325fe0f11bbb8bd5fa0d7c7` |
| `model.safetensors` | 1 503 300 328 | SHA-256 `f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b` |
| `tokenizer.json` | 11 422 654 | SHA-256 `aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4` |
| `tokenizer_config.json` | 9 732 | Git blob SHA-1 `417d038a63fa3de29cfde265caedae14d1a58d92` |
| `vocab.json` | 2 782 833 | Git blob SHA-1 `4783fe10ac3adce15ac8f358ef5462739852c569` |

Los Git blob SHA-1 se usan solo para los archivos pequeños cuya procedencia byte a byte está registrada. **No son SHA-256**. Los archivos grandes almacenados por Xet/LFS tienen SHA-256 explícito.

### Artefacto de inferencia Q8_0

- Repositorio oficial: [Qwen/Qwen3-0.6B-GGUF](https://huggingface.co/Qwen/Qwen3-0.6B-GGUF)
- Revisión inmutable: `ef4088322893040952513f532f736ddeab518403`
- Archivo: `Qwen3-0.6B-Q8_0.gguf`
- Tamaño publicado: 805 MB.
- SHA-256: `12fae8b8f78f0360b498d04c8db7d33aff29ab7d8080231f93a17c18119e6735`
- Xet hash: `bbd895183a95379323d2b4d8bed7a3622c5603012f9c6ea1b0278c5241f8cb54`
- [Descarga fijada por revisión](https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/ef4088322893040952513f532f736ddeab518403/Qwen3-0.6B-Q8_0.gguf)

La página consultada no expuso el tamaño exacto en bytes de este archivo; el manifiesto deja `exact_size_bytes=null` y el verificador usa su SHA-256. No se inventó un tamaño exacto.

El GGUF Q8_0 es el artefacto de ejecución CPU. No sustituye al checkpoint BF16 como oráculo numérico y no se espera igualdad bit a bit entre logits de ambos.

## 2. Descarga reproducible

Requiere el CLI `hf` de `huggingface_hub`. Ejecutar desde la raíz del repositorio:

```bash
set -euo pipefail

df -h .  # Confirma al menos 3 GB libres antes de descargar ambos artefactos.

MODEL_DIR="models/qwen3-0.6b/artifacts"
mkdir -p "$MODEL_DIR"

hf download Qwen/Qwen3-0.6B \
  LICENSE config.json generation_config.json merges.txt \
  model.safetensors tokenizer.json tokenizer_config.json vocab.json \
  --revision c1899de289a04d12100db370d81485cdf75e47ca \
  --local-dir "$MODEL_DIR"

hf download Qwen/Qwen3-0.6B-GGUF Qwen3-0.6B-Q8_0.gguf \
  --revision ef4088322893040952513f532f736ddeab518403 \
  --local-dir "$MODEL_DIR"

python3 scripts/verify_model_manifest.py --model-dir "$MODEL_DIR"
```

El comando no descarga `main`: ambas descargas apuntan a revisiones fijadas. El directorio de artefactos está excluido de Git para evitar subir accidentalmente cientos de megabytes de pesos.

## 3. Verificación de integridad

El verificador usa exclusivamente la biblioteca estándar de Python. Para cada archivo requerido:

1. comprueba que existe;
2. valida el tamaño exacto cuando el manifiesto lo conoce;
3. calcula SHA-256 o Git blob SHA-1, según el tipo de identidad registrado;
4. rechaza archivos ausentes, truncados o con identidad distinta;
5. devuelve código de salida distinto de cero si falla cualquier archivo.

No descarga archivos, no modifica el modelo y no declara compatibilidad de inferencia. Verificar hashes demuestra identidad de artefactos, no corrección del loader ni del runtime.

Pruebas unitarias del verificador:

```bash
python3 tests/test_verify_model_manifest.py
```

## 4. Procedencia y límites

- Los metadatos de los archivos pequeños del checkpoint se contrastaron con el registro de procedencia que identifica explícitamente la revisión upstream y sus Git blob IDs. El espejo consultado no es fuente de descarga ni reemplaza al repositorio Qwen.
- Los SHA-256/Xet del GGUF se tomaron de la página del archivo en el repositorio oficial Qwen, en la revisión fijada.
- Las revisiones y hashes quedan registrados en JSON para que el código de loader no dependa de etiquetas mutables como `main`.
- No se han incorporado pesos al repositorio.
- No se afirma que el archivo GGUF haya sido descargado o validado localmente por este cambio.

## 5. Criterio de cierre A4.1

A4.1 queda documentada cuando el manifiesto, las revisiones, las identidades disponibles, el procedimiento de descarga y el verificador están versionados. La validación local de los nueve artefactos se realizará en el equipo donde se descarguen; hasta entonces, la verificación integral de los archivos se considera pendiente.
