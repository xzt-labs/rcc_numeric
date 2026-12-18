#!/usr/bin/env python3
"""Benchmark RCC versus NumPy for elementwise broadcasting from rank 2 to 5."""

from __future__ import annotations

import csv
import math
import os
import pathlib
import platform
import statistics
import subprocess
import tempfile
import time

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
WARMUPS = 3
REPEATS = 9
VALUE_LEFT = 1.25
VALUE_RIGHT = 2.5


def compile_rcc(build_dir: pathlib.Path) -> pathlib.Path:
    compiler = os.environ.get("CXX", "g++")
    executable = build_dir / "rcc_broadcast_bench"
    command = [
        compiler, "-std=c++17", "-O3", "-DNDEBUG", "-march=native",
        "-Wall", "-Wextra", "-Wpedantic",
        "-I", str(ROOT / "include"),
        str(ROOT / "benchmarks" / "rcc_broadcast_bench.cpp"),
        "-o", str(executable),
    ]
    print("Compilando benchmark RCC:", " ".join(command), flush=True)
    subprocess.run(command, check=True)
    return executable


def cases(dtype: np.dtype):
    full = lambda shape: np.full(shape, VALUE_LEFT, dtype=dtype)
    broadcast = lambda shape: np.full(shape, VALUE_RIGHT, dtype=dtype)
    return {
        "2d_trailing_vector": (
            full((256, 256)), broadcast((256,))
        ),
        "2d_two_axis": (
            full((256, 1)), broadcast((1, 256))
        ),
        "3d_trailing_vector": (
            full((16, 32, 64)), broadcast((64,))
        ),
        "3d_leading_axis": (
            full((16, 32, 64)), broadcast((16, 1, 1))
        ),
        "4d_multi_axis": (
            full((8, 1, 32, 1)), broadcast((1, 16, 1, 16))
        ),
        "5d_multi_axis": (
            full((4, 1, 16, 1, 8)), broadcast((1, 8, 1, 8, 1))
        ),
        "3d_permuted_view": (
            full((16, 32, 64)).transpose(1, 0, 2), broadcast((64,))
        ),
    }


def timed_numpy(left: np.ndarray, right: np.ndarray):
    def operation():
        return np.add(left, right)

    for _ in range(WARMUPS):
        operation()

    samples = []
    checksum = 0.0
    for _ in range(REPEATS):
        start = time.perf_counter_ns()
        output = operation()
        stop = time.perf_counter_ns()
        samples.append((stop - start) / 1000.0)
        checksum += float(np.sum(output, dtype=np.float64))

    return statistics.median(samples), checksum / REPEATS


def main() -> int:
    compiler = os.environ.get("CXX", "g++")
    compiler_version = subprocess.run(
        [compiler, "--version"], check=True, text=True, capture_output=True
    ).stdout.splitlines()[0]
    print(f"CPU: {platform.processor() or platform.machine()}")
    print(f"Logical CPUs: {os.cpu_count()}")
    print(f"Compiler: {compiler_version}")
    print(f"NumPy: {np.__version__}")
    print(f"Warmups: {WARMUPS}; repetitions: {REPEATS}; statistic: median")
    print("Timed region: elementwise add plus output allocation.")
    print("Excluded: input construction, compilation and checksum calculation.")

    with tempfile.TemporaryDirectory(prefix="rcc-broadcast-bench-") as tmp:
        executable = compile_rcc(pathlib.Path(tmp))
        completed = subprocess.run(
            [str(executable)], check=True, text=True, capture_output=True
        )

    rcc_rows = {}
    for row in csv.DictReader(completed.stdout.splitlines()):
        key = (row["dtype"], row["case"])
        rcc_rows[key] = (float(row["median_us"]), float(row["checksum"]))

    rows = []
    for dtype_name, dtype in (("float32", np.dtype(np.float32)),
                              ("float64", np.dtype(np.float64))):
        for case_name, (left, right) in cases(dtype).items():
            numpy_us, numpy_checksum = timed_numpy(left, right)
            rcc_us, rcc_checksum = rcc_rows[(dtype_name, case_name)]
            if not math.isclose(rcc_checksum, numpy_checksum,
                                rel_tol=1e-6, abs_tol=1e-5):
                raise RuntimeError(
                    f"Checksum mismatch for {dtype_name}/{case_name}: "
                    f"RCC={rcc_checksum}, NumPy={numpy_checksum}"
                )
            rows.append((dtype_name, case_name, np.broadcast_shapes(
                left.shape, right.shape
            ), rcc_us, numpy_us, rcc_us / numpy_us))

    print()
    print(f"{'dtype':<8} {'caso':<23} {'shape salida':<22} "
          f"{'elementos':>10} {'RCC us':>11} {'NumPy us':>11} {'RCC/NP':>9}")
    print("-" * 102)
    for dtype_name, case_name, output_shape, rcc_us, numpy_us, ratio in rows:
        elements = math.prod(output_shape)
        print(f"{dtype_name:<8} {case_name:<23} {str(output_shape):<22} "
              f"{elements:>10d} {rcc_us:>11.2f} {numpy_us:>11.2f} "
              f"{ratio:>8.2f}x")

    print()
    print("RCC/NP > 1: NumPy fue más rápido. RCC/NP < 1: RCC fue más rápido.")
    print("Los tiempos incluyen asignación del resultado y excluyen checksum.")
    print("Los resultados solo son comparables en esta máquina y configuración.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
