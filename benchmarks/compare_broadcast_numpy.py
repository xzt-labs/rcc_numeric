#!/usr/bin/env python3
"""Paired RCC/NumPy broadcasting benchmark across output-size tiers."""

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
SIZE = os.environ.get("RCC_BENCH_SIZE", "small").lower()
SCHEDULES = {
    "small": (3, 9, 7),
    "medium": (2, 5, 5),
    "large": (1, 3, 3),
    "xlarge": (1, 3, 3),
}
CASE_NAMES = (
    "2d_trailing_vector", "2d_two_axis", "3d_trailing_vector",
    "3d_leading_axis", "4d_multi_axis", "5d_multi_axis",
    "3d_permuted_view",
)
VALUE_LEFT = 1.25
VALUE_RIGHT = 2.5


def dimensions(size: str) -> dict[str, int]:
    values = {
        "small":  (256, 32, 8, 8, 64),
        "medium": (4096, 512, 128, 128, 1024),
        "large":  (16384, 2048, 512, 512, 4096),
        "xlarge": (65536, 8192, 2048, 2048, 16384),
    }
    if size not in values:
        raise ValueError("RCC_BENCH_SIZE debe ser small, medium, large o xlarge")
    r2, r3, r4, r5, rp = values[size]
    return {"r2": r2, "r3": r3, "r4": r4, "r5": r5, "rp": rp}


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


def make_case(name: str, dtype: np.dtype, dims: dict[str, int]):
    full = lambda shape: np.full(shape, VALUE_LEFT, dtype=dtype)
    broadcast = lambda shape: np.full(shape, VALUE_RIGHT, dtype=dtype)
    r2, r3 = dims["r2"], dims["r3"]
    r4, r5, rp = dims["r4"], dims["r5"], dims["rp"]
    if name == "2d_trailing_vector":
        return full((r2, 256)), broadcast((256,))
    if name == "2d_two_axis":
        return full((r2, 1)), broadcast((1, 256))
    if name == "3d_trailing_vector":
        return full((r3, 32, 64)), broadcast((64,))
    if name == "3d_leading_axis":
        return full((r3, 32, 64)), broadcast((r3, 1, 1))
    if name == "4d_multi_axis":
        return full((r4, 1, 32, 1)), broadcast((1, 16, 1, 16))
    if name == "5d_multi_axis":
        return full((r5, 1, 16, 1, 8)), broadcast((1, 8, 1, 8, 1))
    if name == "3d_permuted_view":
        return full((16, rp, 64)).transpose(1, 0, 2), broadcast((64,))
    raise ValueError(f"Unknown benchmark case: {name}")


def timed_numpy(left: np.ndarray, right: np.ndarray,
                warmups: int, repeats: int):
    for _ in range(warmups):
        np.add(left, right)
    samples = []
    checksum = 0.0
    for _ in range(repeats):
        start = time.perf_counter_ns()
        output = np.add(left, right)
        stop = time.perf_counter_ns()
        samples.append((stop - start) / 1000.0)
        checksum += float(np.sum(output, dtype=np.float64))
    return statistics.median(samples), checksum / repeats


def timed_rcc(executable: pathlib.Path, dtype_name: str, case_name: str,
              size: str):
    env = os.environ.copy()
    env["RCC_BENCH_DTYPE"] = dtype_name
    env["RCC_BENCH_CASE"] = case_name
    env["RCC_BENCH_SIZE"] = size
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
    return ordered[len(ordered) // 4], ordered[(3 * len(ordered)) // 4]


def main() -> int:
    if SIZE not in SCHEDULES:
        raise SystemExit("RCC_BENCH_SIZE debe ser small, medium, large o xlarge")
    warmups, repeats, paired_rounds = SCHEDULES[SIZE]
    dims = dimensions(SIZE)
    compiler = os.environ.get("CXX", "g++")
    compiler_version = subprocess.run(
        [compiler, "--version"], check=True, text=True, capture_output=True
    ).stdout.splitlines()[0]
    print(f"Size tier: {SIZE}")
    print("Target output sizes: small=65,536; medium=1,048,576; "
          "large=4,194,304; xlarge=16,777,216 elements per case")
    print(f"CPU: {platform.processor() or platform.machine()}")
    print(f"Logical CPUs: {os.cpu_count()}")
    print(f"Compiler: {compiler_version}")
    print(f"NumPy: {np.__version__}")
    print(f"Per batch: {warmups} warmups, {repeats} repetitions; "
          f"{paired_rounds} paired rounds; median of batch medians")
    print("Order: RCC/NumPy order alternated and deterministically shuffled per pair.")
    print("Timed region: add operation plus output allocation.")
    print("Excluded: input construction, compilation, process startup and checksum.")
    print("Only one NumPy case is resident at a time; arrays are released between cases.")

    rng = random.Random(20261218)
    with tempfile.TemporaryDirectory(prefix="rcc-broadcast-bench-") as tmp:
        executable = compile_rcc(pathlib.Path(tmp))
        rows = []
        for dtype_name, dtype in (("float32", np.dtype(np.float32)),
                                  ("float64", np.dtype(np.float64))):
            for case_name in CASE_NAMES:
                left, right = make_case(case_name, dtype, dims)
                rcc_batches, numpy_batches = [], []
                rcc_checksums, numpy_checksums = [], []
                for _ in range(paired_rounds):
                    order = ["rcc", "numpy"]
                    rng.shuffle(order)
                    for backend in order:
                        if backend == "rcc":
                            elapsed, checksum = timed_rcc(
                                executable, dtype_name, case_name, SIZE
                            )
                            rcc_batches.append(elapsed)
                            rcc_checksums.append(checksum)
                        else:
                            elapsed, checksum = timed_numpy(
                                left, right, warmups, repeats
                            )
                            numpy_batches.append(elapsed)
                            numpy_checksums.append(checksum)

                rcc_checksum = statistics.mean(rcc_checksums)
                numpy_checksum = statistics.mean(numpy_checksums)
                if not math.isclose(rcc_checksum, numpy_checksum,
                                    rel_tol=1e-6, abs_tol=1e-5):
                    raise RuntimeError(
                        f"Checksum mismatch for {dtype_name}/{case_name}: "
                        f"RCC={rcc_checksum}, NumPy={numpy_checksum}"
                    )

                rcc_us = statistics.median(rcc_batches)
                numpy_us = statistics.median(numpy_batches)
                rq1, rq3 = quartiles(rcc_batches)
                nq1, nq3 = quartiles(numpy_batches)
                shape = np.broadcast_shapes(left.shape, right.shape)
                rows.append((dtype_name, case_name, shape, math.prod(shape),
                             rcc_us, numpy_us, rcc_us / numpy_us,
                             rq1, rq3, nq1, nq3))
                del left, right

    print()
    print(f"{'dtype':<8} {'caso':<23} {'elementos':>10} "
          f"{'RCC us':>10} {'NumPy us':>10} {'RCC/NP':>8} "
          f"{'RCC IQR':>17} {'NP IQR':>17}")
    print("-" * 116)
    for row in rows:
        (dtype_name, case_name, _shape, elements, rcc_us, numpy_us, ratio,
         rq1, rq3, nq1, nq3) = row
        print(f"{dtype_name:<8} {case_name:<23} {elements:>10d} "
              f"{rcc_us:>10.2f} {numpy_us:>10.2f} {ratio:>7.2f}x "
              f"[{rq1:.2f}, {rq3:.2f}]".ljust(100) +
              f"[{nq1:.2f}, {nq3:.2f}]")

    print()
    print("RCC/NP > 1: NumPy fue más rápido. RCC/NP < 1: RCC fue más rápido.")
    print("IQR: rango intercuartílico de las medianas de las rondas emparejadas.")
    print("Es una comparación de llamadas de biblioteca, no de kernels aislados.")
    print("Los resultados solo son comparables en esta máquina y configuración.")
    print("Nota: tiers grandes reducen repeticiones para limitar duración y carga.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
