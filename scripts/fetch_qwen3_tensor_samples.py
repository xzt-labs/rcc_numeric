#!/usr/bin/env python3
"""Fetch small BF16 tensor slices from the pinned public Qwen3-0.6B checkpoint.

The output is a sparse Safetensors-shaped file: it contains the complete
official header and only requested payload ranges. Missing ranges are holes,
not model weights; never use this file for inference.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import struct
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

REPOSITORY = "Qwen/Qwen3-0.6B"
REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
FILE_SIZE = 1_503_300_328
MAX_HEADER_BYTES = 100_000_000
DEFAULT_TENSORS = (
    "model.embed_tokens.weight",
    "model.layers.0.self_attn.q_proj.weight",
    "model.layers.0.self_attn.k_proj.weight",
    "model.layers.0.self_attn.v_proj.weight",
    "model.layers.0.self_attn.o_proj.weight",
    "model.layers.0.self_attn.q_norm.weight",
    "model.layers.0.self_attn.k_norm.weight",
    "model.norm.weight",
)


def reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def range_request(url: str, start: int, end: int, total_expected: int) -> bytes:
    request = urllib.request.Request(
        url,
        headers={
            "Range": f"bytes={start}-{end}",
            "Accept-Encoding": "identity",
            "User-Agent": "rcc-qwen3-range-sampler/1.0",
        },
    )
    try:
        response = urllib.request.urlopen(request, timeout=45)
    except (urllib.error.URLError, TimeoutError) as exc:
        raise RuntimeError(f"range request failed for bytes {start}-{end}: {exc}") from exc
    with response:
        if response.getcode() != 206:
            raise RuntimeError(
                f"server did not honor Range {start}-{end}: HTTP {response.getcode()}"
            )
        final_url = urllib.parse.urlparse(response.geturl())
        if final_url.scheme != "https":
            raise RuntimeError("checkpoint redirect did not remain HTTPS")
        content_range = response.headers.get("Content-Range", "")
        match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", content_range)
        if not match:
            raise RuntimeError(f"invalid Content-Range header: {content_range!r}")
        actual = tuple(map(int, match.groups()))
        expected = (start, end, total_expected)
        if actual != expected:
            raise RuntimeError(f"unexpected Content-Range {actual}; expected {expected}")
        payload = response.read(end - start + 1)
        if len(payload) != end - start + 1:
            raise RuntimeError(f"truncated range response: got {len(payload)} bytes")
        if response.read(1):
            raise RuntimeError("range response returned more bytes than requested")
        return payload


def tensor_elements(shape: list[int]) -> int:
    count = 1
    for dimension in shape:
        if not isinstance(dimension, int) or isinstance(dimension, bool) or dimension < 0:
            raise ValueError("invalid Safetensors shape dimension")
        count *= dimension
    return count


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path,
        default=Path("/tmp/qwen3-0.6b-bf16-samples.safetensors"),
        help="sparse sample file to create",
    )
    parser.add_argument("--reference", type=Path,
                        help="reference JSON path (default: OUTPUT.reference.json)")
    parser.add_argument(
        "--tensor", action="append", dest="tensors",
        help="tensor name to sample; repeat for multiple tensors",
    )
    parser.add_argument("--elements", type=int, default=16)
    parser.add_argument("--element-offset", type=int, default=0)
    args = parser.parse_args()

    if args.elements <= 0 or args.element_offset < 0:
        parser.error("--elements must be positive and --element-offset non-negative")

    url = f"https://huggingface.co/{REPOSITORY}/resolve/{REVISION}/model.safetensors"
    prefix = range_request(url, 0, 7, FILE_SIZE)
    header_length = struct.unpack("<Q", prefix)[0]
    if not 0 < header_length <= MAX_HEADER_BYTES:
        raise ValueError(f"Safetensors header length outside limit: {header_length}")
    header_bytes = range_request(url, 8, 7 + header_length, FILE_SIZE)
    header = json.loads(
        header_bytes.decode("utf-8"), object_pairs_hook=reject_duplicate_keys
    )
    if not isinstance(header, dict):
        raise ValueError("Safetensors header root must be an object")

    data_start = 8 + header_length
    data_size = FILE_SIZE - data_start
    selected = args.tensors or list(DEFAULT_TENSORS)
    if len(set(selected)) != len(selected):
        raise ValueError("duplicate --tensor selection")

    samples: list[dict[str, Any]] = []
    for name in selected:
        descriptor = header.get(name)
        if not isinstance(descriptor, dict):
            raise ValueError(f"tensor missing from pinned checkpoint: {name}")
        if descriptor.get("dtype") != "BF16":
            raise ValueError(f"selected tensor is not BF16: {name}")
        shape, offsets = descriptor.get("shape"), descriptor.get("data_offsets")
        if not isinstance(shape, list) or not isinstance(offsets, list) or len(offsets) != 2:
            raise ValueError(f"malformed tensor descriptor: {name}")
        total_elements = tensor_elements(shape)
        begin, end = offsets
        if (
            not isinstance(begin, int) or isinstance(begin, bool)
            or not isinstance(end, int) or isinstance(end, bool)
            or begin < 0 or end < begin or end > data_size
            or end - begin != total_elements * 2
        ):
            raise ValueError(f"invalid tensor offsets or byte count: {name}")
        if args.element_offset >= total_elements:
            raise ValueError(f"element offset outside tensor {name}: {args.element_offset}")
        count = min(args.elements, total_elements - args.element_offset)
        byte_start = data_start + begin + args.element_offset * 2
        byte_end = byte_start + count * 2 - 1
        raw = range_request(url, byte_start, byte_end, FILE_SIZE)
        bits = [
            f"{struct.unpack_from('<H', raw, index * 2)[0] << 16:08x}"
            for index in range(count)
        ]
        samples.append({
            "name": name, "shape": shape, "dtype": "BF16",
            "element_offset": args.element_offset, "count": count,
            "payload_offset": begin + args.element_offset * 2,
            "f32_bits": bits, "raw_bf16_hex": raw.hex(),
        })

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=args.output.name + ".", suffix=".tmp", dir=args.output.parent
    )
    try:
        os.ftruncate(fd, FILE_SIZE)
        os.pwrite(fd, prefix + header_bytes, 0)
        for sample in samples:
            absolute = data_start + sample["payload_offset"]
            raw = bytes.fromhex(sample["raw_bf16_hex"])
            if os.pwrite(fd, raw, absolute) != len(raw):
                raise OSError(f"short local write for tensor {sample['name']}")
        os.fsync(fd)
        os.close(fd)
        fd = -1
        os.replace(temporary_name, args.output)
    finally:
        if fd >= 0:
            os.close(fd)
        if os.path.exists(temporary_name):
            os.unlink(temporary_name)

    reference_path = args.reference or Path(str(args.output) + ".reference.json")
    reference = {
        "repository": REPOSITORY, "revision": REVISION, "file_size": FILE_SIZE,
        "header_bytes": header_length,
        "method": "official BF16 words expanded to IEEE-754 F32 by shifting 16 bits",
        "tensors": [
            {key: value for key, value in sample.items() if key != "raw_bf16_hex"}
            for sample in samples
        ],
    }
    reference_path.write_text(
        json.dumps(reference, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    print(f"Checkpoint revision: {REVISION}")
    print(f"Original logical size: {FILE_SIZE} bytes")
    print(f"Header: {header_length} bytes")
    print(f"Sparse sample: {args.output}")
    print(f"Physical usage: {os.stat(args.output).st_blocks * 512} bytes")
    print(f"Reference: {reference_path}")
    for sample in samples:
        print(
            f"  {sample['name']}: shape={sample['shape']} "
            f"elements={sample['count']} offset={sample['element_offset']}"
        )
    print("RANGE SAMPLE DOWNLOAD: OK")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
