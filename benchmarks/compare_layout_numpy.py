#!/usr/bin/env python3
"""Compare RCC and NumPy on broadcasting and non-contiguous input layouts."""
from __future__ import annotations

import csv
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import pathlib
import statistics
import subprocess
import tempfile
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
SHAPES = ((128, 128), (512, 512))
REPEATS = 7
WARMUPS = 2
OPERATIONS = (
    "add_row_broadcast",
    "add_outer_broadcast",
    "sqrt_transpose",
    "multiply_scalar",
)


def compile_rcc(build_dir: pathlib.Path) -> pathlib.Path:
    compiler = os.environ.get("CXX", "g++")
    executable = build_dir / "rcc_layout_bench"
    command = [
        compiler, "-std=c++17", "-O3", "-DNDEBUG", "-march=native",
        "-I", str(ROOT / "include"),
        str(ROOT / "benchmarks" / "rcc_layout_bench.cpp"),
        "-o", str(executable),
    ]
    print("Compilando RCC:", " ".join(command), flush=True)
    subprocess.run(command, check=True)
    return executable


def timed_median(fn) -> float:
    for _ in range(WARMUPS):
        out = fn()
        _ = out.flat[out.size // 2]
    samples = []
    for _ in range(REPEATS):
        start = time.perf_counter_ns()
        out = fn()
        _ = out.flat[out.size // 2]
        samples.append((time.perf_counter_ns() - start) / 1000.0)
    return statistics.median(samples)


def run_numpy(dtype: np.dtype, m: int, n: int, operation: str) -> float:
    matrix = np.full((m, n), 1.25, dtype=dtype)
    row = np.full((n,), 2.5, dtype=dtype)
    column = np.full((m, 1), 1.25, dtype=dtype)
    row_matrix = np.full((1, n), 2.5, dtype=dtype)

    if operation == "add_row_broadcast":
        fn = lambda: np.add(matrix, row)
    elif operation == "add_outer_broadcast":
        fn = lambda: np.add(column, row_matrix)
    elif operation == "sqrt_transpose":
        fn = lambda: np.sqrt(matrix.T)
    elif operation == "multiply_scalar":
        fn = lambda: np.multiply(matrix, dtype.type(2))
    else:
        raise ValueError(operation)
    return timed_median(fn)


def main() -> int:
    print("NumPy:", np.__version__)
    print("Casos: broadcasting 2D, entrada transpuesta y escalar")
    print("Shapes:", ", ".join(f"{m}x{n}" for m, n in SHAPES))
    print(f"Mediana de {REPEATS} repeticiones tras {WARMUPS} warmups")

    with tempfile.TemporaryDirectory(prefix="rcc-layout-bench-") as tmp:
        executable = compile_rcc(pathlib.Path(tmp))
        completed = subprocess.run(
            [str(executable)], check=True, text=True, capture_output=True
        )

    rcc_rows = {}
    for row in csv.DictReader(completed.stdout.splitlines()):
        key = (row["dtype"], int(row["m"]), int(row["n"]), row["operation"])
        rcc_rows[key] = float(row["median_us"])

    print()
    print(f"{'dtype':<8} {'shape':<11} {'operacion':<23} "
          f"{'RCC us':>11} {'NumPy us':>11} {'RCC/NumPy':>11}")
    print("-" * 82)
    for dtype_name, dtype in (("float32", np.float32), ("float64", np.float64)):
        for m, n in SHAPES:
            for operation in OPERATIONS:
                key = (dtype_name, m, n, operation)
                rcc_us = rcc_rows[key]
                numpy_us = run_numpy(np.dtype(dtype), m, n, operation)
                ratio = rcc_us / numpy_us if numpy_us else float("inf")
                print(f"{dtype_name:<8} {m}x{n:<7} {operation:<23} "
                      f"{rcc_us:>11.2f} {numpy_us:>11.2f} {ratio:>10.2f}x")

    print()
    print("RCC/NumPy > 1 indica que NumPy fue más rápido.")
    print("Se mide operación + asignación del resultado; no BLAS, GPU ni autograd.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
