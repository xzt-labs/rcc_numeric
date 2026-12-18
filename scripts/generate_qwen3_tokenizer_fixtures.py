#!/usr/bin/env python3
"""Generate deterministic Qwen3 tokenizer fixtures from pinned local artifacts.

This script is a development oracle only. RCC's C++ runtime must not depend on
Python, Transformers, or Hugging Face Tokenizers.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path
from typing import Any


MODEL_REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
EXPECTED_BASE_VOCAB_SIZE = 151643
EXPECTED_TOTAL_VOCAB_SIZE = 151669
MODEL_EMBEDDING_ROWS = 151936
TOKENIZER_JSON_SHA256 = "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"
EXPECTED_ADDED_TOKEN_IDS = {
    "<|endoftext|>": 151643,
    "<|im_start|>": 151644,
    "<|im_end|>": 151645,
    "<think>": 151667,
    "</think>": 151668,
}

CASES = [
    ("ascii_hello", "Hello"),
    ("ascii_sentence", "Hello world"),
    ("ascii_punctuation", "RCC: tensor, matmul, inference!"),
    ("space_prefix", " Hello world"),
    ("repeated_spaces", "dos   espacios    repetidos"),
    ("tabs_and_trailing_space", "inicio\tmedio\tfin "),
    ("spanish_accents", "¿Qué tal? Acción, pingüino y ñandú."),
    ("spanish_uppercase", "ÁÉÍÓÚ Ü Ñ"),
    ("unicode_cjk", "中文测试"),
    ("unicode_cyrillic", "Проверка токенизатора"),
    ("unicode_emoji", "Hola 👋🌍🙂"),
    ("unicode_zwj", "👩‍💻 👨‍👩‍👧‍👦"),
    ("numbers", "1 12 123 1234 9876543210"),
    ("mixed_alphanumeric", "Qwen3-0.6B_v2"),
    ("newlines_lf", "línea uno\nlínea dos\n"),
    ("newlines_crlf", "línea uno\r\n\r\nlínea dos"),
    ("empty", ""),
    ("special_im_start", "<|im_start|>"),
    ("special_im_end", "<|im_end|>"),
    ("special_endoftext", "<|endoftext|>"),
    ("special_think", "<think>"),
    ("special_end_think", "</think>"),
    ("special_in_context", "<|im_start|>user\nHola<|im_end|>"),
    ("special_lookalike_prefix", "<|im_start"),
    ("special_lookalike_suffix", "<|im_start|x>"),
    ("special_embedded", "x<|im_end|>y"),
    ("normalization_nfc", "café"),
    ("normalization_nfd", "cafe\u0301"),
]


def load_tokenizer(model_dir: Path) -> tuple[Any, dict[str, str]]:
    try:
        import transformers
        import tokenizers
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise SystemExit(
            "Faltan dependencias del oráculo. Instala transformers y tokenizers "
            "en un entorno de desarrollo; no se agregan al runtime C++."
        ) from exc

    tokenizer = AutoTokenizer.from_pretrained(
        str(model_dir),
        local_files_only=True,
        trust_remote_code=False,
        use_fast=True,
    )
    if not tokenizer.is_fast:
        raise SystemExit("Se requiere el tokenizer fast basado en tokenizer.json.")
    if getattr(tokenizer, "add_bos_token", False):
        raise SystemExit("El tokenizer local inserta BOS; se esperaba add_bos_token=false.")
    # The model embedding matrix has 151936 rows; the tokenizer itself has
    # 151643 base entries plus 26 added tokens (151669 total).
    if tokenizer.vocab_size != EXPECTED_BASE_VOCAB_SIZE:
        raise SystemExit(
            f"Vocabulario base inesperado: {tokenizer.vocab_size}; "
            f"se esperaba {EXPECTED_BASE_VOCAB_SIZE}."
        )
    if len(tokenizer) != EXPECTED_TOTAL_VOCAB_SIZE:
        raise SystemExit(
            f"Vocabulario total inesperado: {len(tokenizer)}; "
            f"se esperaba {EXPECTED_TOTAL_VOCAB_SIZE}."
        )

    for token, expected_id in EXPECTED_ADDED_TOKEN_IDS.items():
        actual_id = tokenizer.convert_tokens_to_ids(token)
        if actual_id != expected_id:
            raise SystemExit(
                f"ID de AddedToken incorrecto para {token!r}: {actual_id}; "
                f"se esperaba {expected_id}."
            )

    versions = {
        "python": platform.python_version(),
        "transformers": transformers.__version__,
        "tokenizers": tokenizers.__version__,
    }
    return tokenizer, versions


def build_fixture(tokenizer: Any, versions: dict[str, str]) -> dict[str, Any]:
    cases: list[dict[str, Any]] = []
    for case_id, text in CASES:
        token_ids = tokenizer.encode(text, add_special_tokens=False)
        decoded = tokenizer.decode(
            token_ids,
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )
        cases.append(
            {
                "id": case_id,
                "input": text,
                "input_ids": token_ids,
                "decoded": decoded,
            }
        )

    by_id = {case["id"]: case for case in cases}
    if by_id["normalization_nfc"]["input_ids"] != by_id["normalization_nfd"]["input_ids"]:
        raise SystemExit("NFC y NFD no producen los mismos IDs; revisar el normalizador de referencia.")

    all_special_ids = {}
    for token in tokenizer.all_special_tokens:
        token_id = tokenizer.convert_tokens_to_ids(token)
        encoded = tokenizer.encode(token, add_special_tokens=False)
        if encoded != [token_id]:
            raise SystemExit(f"Token especial no indivisible: {token!r}")
        all_special_ids[token] = token_id

    added_tokens = []
    for token_id, added_token in sorted(tokenizer.added_tokens_decoder.items()):
        token = added_token.content
        actual_id = tokenizer.encode(token, add_special_tokens=False)
        if actual_id != [int(token_id)]:
            raise SystemExit(f"AddedToken no indivisible: {token!r} (id {token_id})")
        added_tokens.append({
            "id": int(token_id),
            "content": token,
            "special": bool(added_token.special),
            "normalized": bool(added_token.normalized),
            "lstrip": bool(added_token.lstrip),
            "rstrip": bool(added_token.rstrip),
            "single_word": bool(added_token.single_word),
        })
        cases.append({
            "id": f"added_token_{token_id}",
            "input": token,
            "input_ids": [int(token_id)],
            "decoded": tokenizer.decode(
                [int(token_id)],
                skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            ),
        })

    for token, expected_id in EXPECTED_ADDED_TOKEN_IDS.items():
        case_id = {
            "<|endoftext|>": "special_endoftext",
            "<|im_start|>": "special_im_start",
            "<|im_end|>": "special_im_end",
            "<think>": "special_think",
            "</think>": "special_end_think",
        }[token]
        if by_id[case_id]["input_ids"] != [expected_id]:
            raise SystemExit(f"El AddedToken {token!r} no se codificó como un único ID.")

    return {
        "schema": "rcc-tokenizer-fixtures-v1",
        "model": "Qwen/Qwen3-0.6B",
        "model_revision": MODEL_REVISION,
        "oracle": {
            "implementation": "transformers.AutoTokenizer(use_fast=True)",
            "versions": versions,
            "add_special_tokens": False,
            "skip_special_tokens": False,
            "clean_up_tokenization_spaces": False,
        },
        "expected_base_vocab_size": EXPECTED_BASE_VOCAB_SIZE,
        "expected_total_tokenizer_size": EXPECTED_TOTAL_VOCAB_SIZE,
        "model_embedding_rows": MODEL_EMBEDDING_ROWS,
        "expected_special_ids": all_special_ids,
        "expected_added_tokens": added_tokens,
        "cases": cases,
    }



def cxx_string(value: str) -> str:
    """Encode Unicode text as a safe UTF-8 C++ string literal."""
    pieces = ['"']
    for char in value:
        codepoint = ord(char)
        if char == '"':
            pieces.append(r'\"')
        elif char == "\\":
            pieces.append(r'\\')
        elif char == "\n":
            pieces.append(r'\n')
        elif char == "\r":
            pieces.append(r'\r')
        elif char == "\t":
            pieces.append(r'\t')
        elif codepoint < 0x20 or codepoint == 0x7F:
            pieces.append(f"\\{codepoint:03o}")
        else:
            pieces.append(char)
    pieces.append('"')
    return "".join(pieces)

def write_cpp_fixture(fixture: dict[str, Any], output: Path) -> None:
    """Emit the same oracle cases as a C++ header for the native differential test."""
    cases = fixture["cases"]
    added = fixture["expected_added_tokens"]
    lines = [
        "#pragma once",
        "",
        "#include <array>",
        "#include <cstddef>",
        "#include <cstdint>",
        "#include <string_view>",
        "#include <vector>",
        "",
        "namespace rcc::tokenizer_fixtures {",
        "struct Case {",
        "    std::string_view id;",
        "    std::string_view input;",
        "    std::vector<std::int32_t> input_ids;",
        "    std::string_view decoded;",
        "};",
        "struct AddedToken {",
        "    std::int32_t id;",
        "    std::string_view content;",
        "    bool special;",
        "    bool normalized;",
        "    bool lstrip;",
        "    bool rstrip;",
        "    bool single_word;",
        "};",
        f'inline constexpr std::string_view tokenizer_json_sha256 = {cxx_string(fixture["tokenizer_json_sha256"])};',
        f'inline constexpr std::size_t expected_base_vocab_size = {fixture["expected_base_vocab_size"]};',
        f'inline constexpr std::size_t expected_total_tokenizer_size = {fixture["expected_total_tokenizer_size"]};',
        f'inline constexpr std::size_t model_embedding_rows = {fixture["model_embedding_rows"]};',
        f"inline const std::array<Case, {len(cases)}> cases{{{{",
    ]
    for case in cases:
        ids = ", ".join(str(int(token_id)) for token_id in case["input_ids"])
        lines.append(
            "    {" + ", ".join((
                cxx_string(case["id"]),
                cxx_string(case["input"]),
                "{" + ids + "}",
                cxx_string(case["decoded"]),
            )) + "},"
        )
    lines.extend([
        "}};",
        f"inline constexpr std::array<AddedToken, {len(added)}> added_tokens{{{{",
    ])
    for token in added:
        lines.append(
            "    {" + ", ".join((
                str(int(token["id"])),
                cxx_string(token["content"]),
                str(bool(token["special"])).lower(),
                str(bool(token["normalized"])).lower(),
                str(bool(token["lstrip"])).lower(),
                str(bool(token["rstrip"])).lower(),
                str(bool(token["single_word"])).lower(),
            )) + "},"
        )
    lines.extend([
        "}};",
        "}  // namespace rcc::tokenizer_fixtures",
        "",
    ])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines), encoding="utf-8")

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("tests/fixtures/qwen3-0.6b-tokenizer-reference.json"),
    )
    parser.add_argument(
        "--cpp-output",
        type=Path,
        default=Path("tests/fixtures/qwen3-0.6b-tokenizer-reference.hpp"),
        help="C++ header generated from the same oracle fixture for native differential tests.",
    )
    args = parser.parse_args()

    required = (
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.json",
        "merges.txt",
    )
    missing = [name for name in required if not (args.model_dir / name).is_file()]
    if missing:
        raise SystemExit(
            "Faltan artefactos locales: " + ", ".join(missing)
            + ". No se realiza ninguna descarga automática."
        )

    tokenizer_json = args.model_dir / "tokenizer.json"
    digest = hashlib.sha256(tokenizer_json.read_bytes()).hexdigest()
    if digest != TOKENIZER_JSON_SHA256:
        raise SystemExit(
            f"SHA-256 de tokenizer.json incorrecto: {digest}; "
            f"se esperaba {TOKENIZER_JSON_SHA256}."
        )

    tokenizer, versions = load_tokenizer(args.model_dir)
    fixture = build_fixture(tokenizer, versions)
    fixture["tokenizer_json_sha256"] = digest
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(fixture, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    write_cpp_fixture(fixture, args.cpp_output)
    print(f"Fixture generado: {args.output}")
    print(f"Fixture C++ generado: {args.cpp_output}")
    print(f"Casos: {len(fixture['cases'])}")
    print(f"Oráculo: Transformers {versions['transformers']}, "
          f"Tokenizers {versions['tokenizers']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
