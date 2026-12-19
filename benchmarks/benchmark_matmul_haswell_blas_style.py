#!/usr/bin/env python3
"""Compare RCC baseline with a Haswell BLAS-style packed-panel kernel."""
import argparse
import json
import pathlib
import statistics
import subprocess
import tempfile
import time

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

SHAPES = (
    (384, 256, 384),
    (512, 384, 512),
    (768, 512, 768),
    (383, 255, 383),
    (385, 257, 385),
)
DTYPES = (("f32", np.float32), ("f64", np.float64))
EDGE_SHAPES = (
    (7, 5, 13),
    (13, 0, 9),
    (0, 5, 7),
    (5, 7, 0),
    (1, 17, 1),
)

def matrices(dtype, m, k, n):
    def make(rows, cols, seed):
        values = np.arange(rows * cols, dtype=np.int64)
        values = (((values * 37 + seed * 19) % 101) - 50).astype(dtype)
        return values.reshape(rows, cols) / dtype(101)
    return make(m, k, 11), make(n, k, 17).T

def invoke(exe, mode, dtype_name, m, k, n, path):
    command = [exe, mode, dtype_name, str(m), str(k), str(n), str(path)]
    result = subprocess.run(command, check=True, text=True, capture_output=True)
    return float(json.loads(result.stdout)["elapsed_us"])

def validate(exe, dtype_name, dtype, m, k, n, a, b, path):
    expected = a @ b
    for mode in ("baseline", "blas_style"):
        invoke(exe, mode, dtype_name, m, k, n, path)
        raw = np.fromfile(path, dtype=dtype)
        if raw.size != m * n:
            raise RuntimeError(
                f"wrong output size: {dtype_name} {(m, k, n)} {mode}"
            )
        actual = raw.reshape(m, n)
        if not np.allclose(
            actual, expected,
            rtol=5e-5 if dtype == np.float32 else 1e-12,
            atol=5e-6 if dtype == np.float32 else 1e-13,
        ):
            difference = np.abs(actual - expected)
            index = np.unravel_index(np.argmax(difference), difference.shape)
            raise RuntimeError(
                f"numerical mismatch: {dtype_name} {(m, k, n)} {mode}; "
                f"max_abs={difference[index]} at {index}; "
                f"actual={actual[index]} expected={expected[index]}"
            )

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", required=True)
    parser.add_argument("--rounds", type=int, default=9)
    parser.add_argument("--only-large", action="store_true")
    args = parser.parse_args()
    if args.rounds < 5:
        raise SystemExit("--rounds must be >= 5")

    with threadpool_limits(limits=1):
        pools = threadpool_info()
        if not pools or any(pool.get("num_threads") != 1 for pool in pools):
            raise SystemExit(f"BLAS thread limit not verified: {pools}")
        print(json.dumps({"blas_pools": pools, "rounds": args.rounds}), flush=True)

        shapes = SHAPES[:3] if args.only_large else SHAPES
        with tempfile.NamedTemporaryFile(delete=False) as temporary:
            output_path = temporary.name
        try:
            for dtype_name, dtype in DTYPES:
                for m, k, n in shapes:
                    a, b = matrices(dtype, m, k, n)
                    validate(
                        args.binary, dtype_name, dtype, m, k, n,
                        a, b, output_path
                    )

                    samples = {
                        "baseline": [],
                        "blas_style": [],
                        "numpy": [],
                    }
                    modes = ("baseline", "blas_style", "numpy")
                    for round_index in range(args.rounds):
                        order = list(modes)
                        if round_index % 2:
                            order.reverse()
                        for mode in order:
                            if mode == "numpy":
                                start = time.perf_counter_ns()
                                result = a @ b
                                elapsed = (time.perf_counter_ns() - start) / 1000
                                # Keep the newly allocated output alive to the stop.
                                if result.shape != (m, n):
                                    raise RuntimeError("unexpected NumPy output shape")
                            else:
                                elapsed = invoke(
                                    args.binary, mode, dtype_name,
                                    m, k, n, output_path
                                )
                            samples[mode].append(elapsed)

                    medians = {
                        mode: statistics.median(values)
                        for mode, values in samples.items()
                    }
                    print(json.dumps({
                        "dtype": dtype_name,
                        "shape": [m, k, n],
                        "median_us": medians,
                        "samples_us": samples,
                        "blas_style_vs_baseline": (
                            medians["baseline"] / medians["blas_style"]
                        ),
                        "blas_style_vs_numpy": (
                            medians["blas_style"] / medians["numpy"]
                        ),
                        "validation": "passed",
                        "output_allocation_timed": True,
                        "panel_packing_and_scratch_allocation_timed": True,
                        "blas_threads": 1,
                    }), flush=True)
        finally:
            pathlib.Path(output_path).unlink(missing_ok=True)

        for dtype_name, dtype in DTYPES:
            for m, k, n in EDGE_SHAPES:
                a, b = matrices(dtype, m, k, n)
                validate(
                    args.binary, dtype_name, dtype, m, k, n,
                    a, b, output_path
                )
                print(json.dumps({
                    "dtype": dtype_name,
                    "shape": [m, k, n],
                    "edge_validation": "passed",
                }), flush=True)

if __name__ == "__main__":
    main()
