#!/usr/bin/env python3
"""Paired RCC/NumPy broadcasting benchmark with alternating measurement order."""

from __future__ import annotations

import csv
import math
import os
import pathlib
import platform
import random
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
PAIRED_ROUNDS = 7
VALUE_LEFT = 1.25
VALUE_RIGHT = 2.5
CASE_NAMES = (
    "2d_trailing_vector", "2d_two_axis", "3d_trailing_vector",
    "3d_leading_axis", "4d_multi_axis", "5d_multi_axis",
    "3d_permuted_view",
)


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
        "2d_trailing_vector": (full((256, 256)), broadcast((256,))),
        "2d_two_axis": (full((256, 1)), broadcast((1, 256))),
        "3d_trailing_vector": (full((16, 32, 64)), broadcast((64,))),
        "3d_leading_axis": (full((16, 32, 64)), broadcast((16, 1, 1))),
        "4d_multi_axis": (full((8, 1, 32, 1)), broadcast((1, 16, 1, 16))),
        "5d_multi_axis": (
            full((4, 1, 16, 1, 8)), broadcast((1, 8, 1, 8, 1))
        ),
        "3d_permuted_view": (
            full((16, 32, 64)).transpose(1, 0, 2), broadcast((64,))
        ),
    }


def timed_numpy(left: np.ndarray, right: np.ndarray):
    for _ in range(WARMUPS):
        np.add(left, right)

    samples = []
    checksum = 0.0
    for _ in range(REPEATS):
        start = time.perf_counter_ns()
        output = np.add(left, right)
        stop = time.perf_counter_ns()
        samples.append((stop - start) / 1000.0)
        checksum += float(np.sum(output, dtype=np.float64))

    return statistics.median(samples), checksum / REPEATS


def timed_rcc(executable: pathlib.Path, dtype_name: str, case_name: str):
    env = os.environ.copy()
    env["RCC_BENCH_DTYPE"] = dtype_name
    env["RCC_BENCH_CASE"] = case_name
    completed = subprocess.run(
        [str(executable)], check=True, text=True, capture_output=True, env=env
    )
    rows = list(csv.DictReader(completed.stdout.splitlines()))
    if len(rows) != 1:
        raise RuntimeError(
            f"Expected one RCC result for {dtype_name}/{case_name}, got {len(rows)}"
        )
    row = rows[0]
    return float(row["median_us"]), float(row["checksum"])


def quartiles(values):
    ordered = sorted(values)
    return (ordered[len(ordered) // 4], ordered[(3 * len(ordered)) // 4])


def main() -> int:
    compiler = os.environ.get("CXX", "g++")
    compiler_version = subprocess.run(
        [compiler, "--version"], check=True, text=True, capture_output=True
    ).stdout.splitlines()[0]
    print(f"CPU: {platform.processor() or platform.machine()}")
    print(f"Logical CPUs: {os.cpu_count()}")
    print(f"Compiler: {compiler_version}")
    print(f"NumPy: {np.__version__}")
    print(
        f"Per batch: {WARMUPS} warmups, {REPEATS} repetitions; "
        f"{PAIRED_ROUNDS} paired rounds; median of batch medians"
    )
    print("Order: RCC/NumPy order alternated and deterministically shuffled per pair.")
    print("Timed region: add operation plus output allocation.")
    print("Excluded: input construction, compilation, process startup and checksum.")

    rng = random.Random(20261218)
    with tempfile.TemporaryDirectory(prefix="rcc-broadcast-bench-") as tmp:
        executable = compile_rcc(pathlib.Path(tmp))
        rows = []
        for dtype_name, dtype in (("float32", np.dtype(np.float32)),
                                  ("float64", np.dtype(np.float64))):
            for case_name, (left, right) in cases(dtype).items():
                rcc_batches = []
                numpy_batches = []
                rcc_checksums = []
                numpy_checksums = []

                for _ in range(PAIRED_ROUNDS):
                    order = ["rcc", "numpy"]
                    rng.shuffle(order)
                    for backend in order:
                        if backend == "rcc":
                            elapsed, checksum = timed_rcc(
                                executable, dtype_name, case_name
                            )
                            rcc_batches.append(elapsed)
                            rcc_checksums.append(checksum)
                        else:
                            elapsed, checksum = timed_numpy(left, right)
                            numpy_batches.append(elapsed)
                            numpy_checksums.append(checksum)

                rcc_checksum = statistics.mean(rcc_checksums)
                numpy_checksum = statistics.mean(numpy_checksums)
                if not math.isclose(
                    rcc_checksum, numpy_checksum, rel_tol=1e-6, abs_tol=1e-5
                ):
                    raise RuntimeError(
                        f"Checksum mismatch for {dtype_name}/{case_name}: "
                        f"RCC={rcc_checksum}, NumPy={numpy_checksum}"
                    )

                rcc_us = statistics.median(rcc_batches)
                numpy_us = statistics.median(numpy_batches)
                rcc_q1, rcc_q3 = quartiles(rcc_batches)
                numpy_q1, numpy_q3 = quartiles(numpy_batches)
                output_shape = np.broadcast_shapes(left.shape, right.shape)
                rows.append((
                    dtype_name, case_name, output_shape, math.prod(output_shape),
                    rcc_us, numpy_us, rcc_us / numpy_us,
                    rcc_q1, rcc_q3, numpy_q1, numpy_q3,
                ))

    print()
    print(
        f"{'dtype':<8} {'caso':<23} {'elementos':>10} "
        f"{'RCC us':>10} {'NumPy us':>10} {'RCC/NP':>8} "
        f"{'RCC IQR':>17} {'NP IQR':>17}"
    )
    print("-" * 116)
    for row in rows:
        (dtype_name, case_name, _shape, elements, rcc_us, numpy_us, ratio,
         rq1, rq3, nq1, nq3) = row
        print(
            f"{dtype_name:<8} {case_name:<23} {elements:>10d} "
            f"{rcc_us:>10.2f} {numpy_us:>10.2f} {ratio:>7.2f}x "
            f"[{rq1:.2f}, {rq3:.2f}]".ljust(100) +
            f"[{nq1:.2f}, {nq3:.2f}]"
        )

    print()
    print("RCC/NP > 1: NumPy fue más rápido. RCC/NP < 1: RCC fue más rápido.")
    print("IQR: rango intercuartílico de las medianas de las rondas emparejadas.")
    print("Es una comparación de llamadas de biblioteca, no de kernels aislados.")
    print("Los resultados solo son comparables en esta máquina y configuración.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
