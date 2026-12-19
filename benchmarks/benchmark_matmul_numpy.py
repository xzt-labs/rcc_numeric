#!/usr/bin/env python3
"""Fair single-thread NumPy vs RCC rows8_register transposed-RHS benchmark.

Inputs are constructed once per case, outside both timed regions. RCC and
NumPy receive the same deterministic float32/float64 values and the same
logical B view (a transpose of an N x K C-contiguous base). Each timed call
allocates its own M x N output. Output serialization and correctness checks
are outside the timed regions.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import statistics
import subprocess
import sys
import tempfile
import time

# Set common BLAS controls before importing NumPy; threadpoolctl below verifies
# and enforces the runtime limit for libraries that support it.
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
             "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

try:
    import numpy as np
    from threadpoolctl import threadpool_info, threadpool_limits
except ImportError as exc:
    raise SystemExit("Requires numpy and threadpoolctl: python3 -m pip install numpy threadpoolctl") from exc


SHAPES = ((384, 256, 384), (512, 384, 512),
          (768, 512, 768), (1024, 768, 1024))


def matrices(dtype, m, k, n):
    def make(rows, cols, seed):
        index = np.arange(rows * cols, dtype=np.int64)
        values = ((index * 37 + seed * 19) % 101) - 50
        # Match C++: cast each integer to T, then divide by T(101).
        return values.astype(dtype).reshape(rows, cols) / dtype(101)
    a = make(m, k, 11)
    b_storage = make(n, k, 17)
    b = b_storage.T
    assert a.flags.c_contiguous
    assert b.shape == (k, n) and b.strides == (b.itemsize, k * b.itemsize)
    return a, b


def run_rcc(binary, dtype_name, m, k, n, output_path):
    result = subprocess.run(
        [binary, "--numpy-compatible", dtype_name, str(m), str(k), str(n), str(output_path)],
        check=True, text=True, capture_output=True,
    )
    rows = [line for line in result.stdout.splitlines() if line.startswith("{")]
    if not rows:
        raise RuntimeError("RCC benchmark emitted no JSON timing")
    return json.loads(rows[-1])["rows8_register_us"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rcc-binary", required=True)
    parser.add_argument("--rounds", type=int, default=9)
    parser.add_argument("--output-dir", default="/tmp/rcc-numpy-matmul-results")
    args = parser.parse_args()
    if args.rounds < 5:
        raise SystemExit("--rounds must be at least 5")

    binary = str(pathlib.Path(args.rcc_binary).resolve())
    if not os.path.isfile(binary) or not os.access(binary, os.X_OK):
        raise SystemExit(f"RCC executable not found or not executable: {binary}")
    output_dir = pathlib.Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with threadpool_limits(limits=1):
        pools = threadpool_info()
        active = [p.get("num_threads") for p in pools if p.get("user_api") == "blas"]
        if not active or any(n != 1 for n in active):
            raise SystemExit(f"Could not enforce one BLAS thread: {pools}")

        print(json.dumps({"environment": {
            "numpy": np.__version__, "blas_threadpools": pools,
            "rounds": args.rounds, "timed_region": "matmul plus output allocation",
            "input_generation_timed": False, "output_validation_timed": False,
            "output_serialization_timed": False,
        }}), flush=True)

        for dtype_name, dtype in (("f32", np.float32), ("f64", np.float64)):
            for m, k, n in SHAPES:
                a, b = matrices(dtype, m, k, n)
                # Warm both implementations before collecting samples.
                warmup_result = a @ b
                del warmup_result
                with tempfile.NamedTemporaryFile(prefix="rcc-numpy-", suffix=".bin",
                                                  dir=output_dir, delete=False) as tmp:
                    output_path = tmp.name
                try:
                    _ = run_rcc(binary, dtype_name, m, k, n, output_path)
                    rcc_times, numpy_times = [], []
                    for rep in range(args.rounds):
                        # Alternate order to limit systematic order/frequency bias.
                        if rep % 2 == 0:
                            rcc_times.append(run_rcc(binary, dtype_name, m, k, n, output_path))
                            start = time.perf_counter_ns()
                            result = a @ b
                            numpy_times.append((time.perf_counter_ns() - start) / 1000.0)
                            del result
                        else:
                            start = time.perf_counter_ns()
                            result = a @ b
                            numpy_times.append((time.perf_counter_ns() - start) / 1000.0)
                            rcc_times.append(run_rcc(binary, dtype_name, m, k, n, output_path))

                    # The final RCC result is serialized by the C++ harness after
                    # timing. Read/compare outside both measured regions.
                    rcc_result = np.fromfile(output_path, dtype=dtype).reshape(m, n)
                    # Recompute NumPy output once for comparison; not timed.
                    numpy_result = a @ b
                    abs_error = float(np.max(np.abs(rcc_result - numpy_result)))
                    denom = np.maximum(np.abs(numpy_result), np.finfo(dtype).tiny)
                    rel_error = float(np.max(np.abs(rcc_result - numpy_result) / denom))
                    if not np.allclose(rcc_result, numpy_result,
                                       rtol=5e-5 if dtype == np.float32 else 1e-12,
                                       atol=5e-6 if dtype == np.float32 else 1e-13,
                                       equal_nan=True):
                        raise RuntimeError(f"Numerical mismatch for {dtype_name} {m}x{k}x{n}")

                    rcc_med = statistics.median(rcc_times)
                    numpy_med = statistics.median(numpy_times)
                    print(json.dumps({
                        "dtype": "float32" if dtype_name == "f32" else "float64",
                        "m": m, "k": k, "n": n, "rounds": args.rounds,
                        "rcc_register_median_us": rcc_med,
                        "numpy_matmul_median_us": numpy_med,
                        "rcc_over_numpy": rcc_med / numpy_med,
                        "max_abs_error": abs_error, "max_rel_error": rel_error,
                        "rcc_samples_us": rcc_times, "numpy_samples_us": numpy_times,
                    }), flush=True)
                finally:
                    pathlib.Path(output_path).unlink(missing_ok=True)


if __name__ == "__main__":
    main()
