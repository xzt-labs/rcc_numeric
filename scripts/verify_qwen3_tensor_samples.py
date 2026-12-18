#!/usr/bin/env python3
"""Compare RCC's C++ BF16 slice probe against the independent range reference."""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any


SAMPLE_LINE = re.compile(
    r"^QWEN3 SAMPLE (.+) count=(\d+) f32_bits=([0-9a-f,]*)$"
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True,
                        help="compiled test_qwen3_safetensors executable")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--samples", type=Path, required=True,
                        help="sparse sample Safetensors file from the range fetcher")
    parser.add_argument("--reference", type=Path,
                        help="reference JSON (default: SAMPLES.reference.json)")
    args = parser.parse_args()

    reference_path = args.reference or Path(str(args.samples) + ".reference.json")
    try:
        reference: dict[str, Any] = json.loads(
            reference_path.read_text(encoding="utf-8")
        )
    except (OSError, json.JSONDecodeError) as exc:
        print(f"ERROR: cannot read reference JSON: {exc}", file=sys.stderr)
        return 2

    if reference.get("repository") != "Qwen/Qwen3-0.6B" or reference.get(
        "revision"
    ) != "c1899de289a04d12100db370d81485cdf75e47ca":
        print("ERROR: reference does not identify the pinned Qwen3-0.6B revision", file=sys.stderr)
        return 2

    tensors = reference.get("tensors")
    if not isinstance(tensors, list) or len(tensors) != 8:
        print("ERROR: reference contains no tensor samples", file=sys.stderr)
        return 2

    try:
        result = subprocess.run(
            [str(args.binary), str(args.config), str(args.samples), "--probe"],
            check=False, capture_output=True, text=True,
        )
    except OSError as exc:
        print(f"ERROR: cannot execute C++ probe: {exc}", file=sys.stderr)
        return 2
    if result.returncode != 0:
        sys.stderr.write(result.stderr)
        sys.stderr.write(result.stdout)
        return result.returncode or 1

    actual: dict[str, tuple[int, list[str]]] = {}
    for line in result.stdout.splitlines():
        match = SAMPLE_LINE.fullmatch(line)
        if not match:
            continue
        name, count_text, bits_text = match.groups()
        actual[name] = (
            int(count_text),
            bits_text.split(",") if bits_text else [],
        )

    failures = 0
    for expected in tensors:
        name = expected.get("name")
        count = expected.get("count")
        bits = expected.get("f32_bits")
        observed = actual.get(name)
        if observed is None:
            print(f"FAIL {name}: C++ probe did not emit this tensor")
            failures += 1
            continue
        if observed[0] != count or observed[1] != bits:
            print(f"FAIL {name}: C++ F32 bits differ from BF16 reference")
            print(f"  expected: {bits}")
            print(f"  actual:   {observed[1]}")
            failures += 1
        else:
            print(f"OK   {name}: {count} BF16 values match bit-for-bit")

    if len(actual) != len(tensors):
        print(
            f"FAIL sample count: C++ emitted {len(actual)} tensors; "
            f"reference contains {len(tensors)}"
        )
        failures += 1

    if failures:
        print(f"BF16 SAMPLE COMPARISON: FAIL ({failures} mismatches)")
        return 1
    print(f"BF16 SAMPLE COMPARISON: OK ({len(tensors)} tensors)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
