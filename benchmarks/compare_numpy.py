#!/usr/bin/env python3
"""Reproducible RCC Tensor vs NumPy elementwise baseline.

Builds the RCC C++ benchmark with the local compiler, then compares median
operation latency with NumPy on identical 1-D float32/float64 inputs.
No files are written into the repository except the temporary build directory.
"""
from __future__ import annotations

import csv
import os
import pathlib
import statistics
import subprocess
import sys
import tempfile
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
SIZES = (1024, 8192, 65536, 262144)
REPEATS = 5
WARMUPS = 1


def compile_rcc(build_dir: pathlib.Path) -> pathlib.Path:
    compiler = os.environ.get("CXX", "g++")
    executable = build_dir / "rcc_numpy_bench"
    command = [
        compiler, "-std=c++17", "-O3", "-DNDEBUG", "-march=native",
        "-I", str(ROOT / "include"),
        str(ROOT / "benchmarks" / "rcc_numpy_bench.cpp"),
        "-o", str(executable),
    ]
    print("Compilando RCC:", " ".join(command), flush=True)
    subprocess.run(command, check=True)
    return executable


def run_numpy(dtype: np.dtype, n: int, operation: str) -> float:
    a = np.full(n, 1.25, dtype=dtype)
    b = np.full(n, 2.5, dtype=dtype)

    if operation == "add":
        fn = lambda: np.add(a, b)
    elif operation == "multiply_scalar":
        fn = lambda: np.multiply(a, dtype.type(2))
    elif operation == "sqrt":
        fn = lambda: np.sqrt(a)
    else:
        raise ValueError(operation)

    for _ in range(WARMUPS):
        out = fn()
        _ = out[n // 2]

    samples = []
    for _ in range(REPEATS):
        start = time.perf_counter_ns()
        out = fn()
        _ = out[n // 2]
        samples.append((time.perf_counter_ns() - start) / 1000.0)
    return statistics.median(samples)


def main() -> int:
    # Keep the comparison single-threaded; these kernels are elementwise.
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"

    print("NumPy:", np.__version__)
    print("CPU benchmark: float32/float64, contiguous 1-D arrays")
    print("Sizes:", ", ".join(map(str, SIZES)))
    print("Timing: median of", REPEATS, "runs after", WARMUPS, "warmups")

    with tempfile.TemporaryDirectory(prefix="rcc-numpy-bench-") as tmp:
        executable = compile_rcc(pathlib.Path(tmp))
        completed = subprocess.run(
            [str(executable)], check=True, text=True, capture_output=True
        )

    rcc_rows = {}
    for row in csv.DictReader(completed.stdout.splitlines()):
        key = (row["dtype"], int(row["n"]), row["operation"])
        rcc_rows[key] = float(row["median_us"])

    print()
    print(f"{'dtype':<8} {'N':>9} {'operacion':<17} {'RCC us':>12} "
          f"{'NumPy us':>12} {'RCC/NumPy':>12}")
    print("-" * 76)

    for dtype_name, dtype in (("float32", np.float32), ("float64", np.float64)):
        for n in SIZES:
            for operation in ("add", "multiply_scalar", "sqrt"):
                key = (dtype_name, n, operation)
                rcc_us = rcc_rows[key]
                numpy_us = run_numpy(np.dtype(dtype), n, operation)
                ratio = rcc_us / numpy_us if numpy_us else float("inf")
                print(f"{dtype_name:<8} {n:>9,d} {operation:<17} "
                      f"{rcc_us:>12.2f} {numpy_us:>12.2f} {ratio:>11.2f}x")

    print()
    print("Interpretacion: RCC/NumPy > 1 significa que NumPy fue mas rapido.")
    print("Este benchmark mide latencia de operaciones y asignacion del resultado;")
    print("no mide BLAS, GPU, autograd ni multiplicacion matricial.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
