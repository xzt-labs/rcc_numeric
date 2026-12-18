#!/usr/bin/env python3
"""Validate independent scalar-reference fixtures for Qwen3 math primitives."""
from __future__ import annotations
import json, math, sys
from pathlib import Path
from typing import Any

PINNED_REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"

def close(actual: float, expected: float, atol: float, rtol: float) -> bool:
    return abs(actual - expected) <= atol + rtol * abs(expected)

def rms_norm(values: list[float], weight: list[float], epsilon: float) -> list[float]:
    mean_square = sum(value * value for value in values) / len(values)
    inverse_rms = 1.0 / math.sqrt(mean_square + epsilon)
    return [value * inverse_rms * scale for value, scale in zip(values, weight)]

def rope_split_half(values: list[float], position: int, theta: float) -> list[float]:
    dimension = len(values)
    if dimension == 0 or dimension % 2:
        raise ValueError("RoPE dimension must be positive and even")
    half = dimension // 2
    result = [0.0] * dimension
    for index in range(half):
        angle = position * theta ** (-index / half)
        cosine, sine = math.cos(angle), math.sin(angle)
        result[index] = values[index] * cosine - values[index + half] * sine
        result[index + half] = values[index + half] * cosine + values[index] * sine
    return result

def compare_case(name: str, actual: list[float], expected: list[float], atol: float, rtol: float) -> None:
    if len(actual) != len(expected):
        raise ValueError(f"{name}: length mismatch")
    for index, (got, want) in enumerate(zip(actual, expected)):
        if not close(got, want, atol, rtol):
            raise ValueError(f"{name}[{index}]: expected {want:.17g}, got {got:.17g}")

def main() -> int:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("tests/fixtures/qwen3_math_reference.json")
    try:
        data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        if data.get("schema") != "rcc-qwen3-math-fixtures-v1":
            raise ValueError("unknown fixture schema")
        reference = data.get("reference", {})
        if reference.get("revision") != PINNED_REVISION:
            raise ValueError("fixture revision is not the pinned Qwen3-0.6B revision")
        if "not yet exported by Hugging Face" not in reference.get("not_claimed", ""):
            raise ValueError("fixture provenance must retain the HF-oracle limitation")
        tol, rms_cases, rope_cases = data["tolerances"], data["rms_norm"], data["rope_split_half"]
        if not rms_cases or not rope_cases:
            raise ValueError("RMSNorm and split-half RoPE fixtures are both required")
        for case in rms_cases:
            compare_case(case["name"], rms_norm(case["input"], case["weight"], case["epsilon"]),
                         case["expected"], tol["rms_norm_atol"], tol["rms_norm_rtol"])
            print(f"OK RMSNorm reference: {case['name']}")
        for case in rope_cases:
            compare_case(case["name"], rope_split_half(case["input"], case["position"], case["theta"]),
                         case["expected"], tol["rope_atol"], tol["rope_rtol"])
            print(f"OK RoPE split-half reference: {case['name']}")
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(f"QWEN3 MATH FIXTURES: OK ({len(rms_cases)} RMSNorm, {len(rope_cases)} RoPE)")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
