#!/usr/bin/env python3
"""NumPy counterpart to benchmark_linalg --suite reductions.

The input formula, tensor shapes, operation list, warmups, rounds, repetitions,
and checksum traversal mirror benchmarks/benchmark_linalg.cpp. NumPy calls are
timed through their public Python API, so Python call overhead is intentionally
included and must be reported as part of this comparison.
"""
from __future__ import annotations

import argparse
import os
import platform
import statistics
import sys
import time
from typing import Callable

# Pin common numerical runtimes to one worker before importing NumPy.
for _name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_name] = "1"

import numpy as np  # noqa: E402


def make_tensor(shape: tuple[int, int, int], dtype: np.dtype) -> np.ndarray:
    count = shape[0] * shape[1] * shape[2]
    # Match C++ make_tensor<T>: cast each ((i % 101) - 50) / 51 value
    # to the requested dtype before constructing the C-contiguous tensor.
    indices = np.arange(count, dtype=np.int64)
    values = ((indices % 101) - 50).astype(np.float64) / 51.0
    return values.astype(dtype).reshape(shape)


def checksum(output: object) -> float:
    values = np.asarray(output).reshape(-1)
    result = 0.0
    for index, value in enumerate(values):
        result += float(value) * (1.0 + float(index % 17) / 17.0)
    return result


def measure(
    name: str,
    warmups: int,
    rounds: int,
    repetitions: int,
    function: Callable[[], object],
    sink: list[float],
) -> None:
    print(f"[ RUN      ] {name}", flush=True)

    for _ in range(warmups):
        output = function()
        sink[0] += checksum(output)

    samples: list[float] = []
    observed_checksum = 0.0
    for _ in range(rounds):
        output: object = None
        start = time.perf_counter_ns()
        for _ in range(repetitions):
            output = None  # release the previous result before the next allocation
            output = function()
        stop = time.perf_counter_ns()

        observed_checksum = checksum(output)
        samples.append((stop - start) / 1000.0 / repetitions)
        sink[0] += observed_checksum

    samples.sort()
    median = statistics.median(samples)
    q1 = samples[(len(samples) - 1) // 4]
    q3 = samples[((len(samples) - 1) * 3) // 4]
    print(
        f"[       OK ] {name} median_us={median:.2f} "
        f"iqr_us={q3 - q1:.2f} checksum={observed_checksum:.8f}",
        flush=True,
    )


def run_reductions(dtype_name: str, dtype: np.dtype, profile: str, sink: list[float]) -> None:
    if profile == "full":
        shape = (64, 128, 64)
        warmups, rounds, repetitions = 2, 5, 9
    else:
        shape = (32, 64, 32)
        warmups, rounds, repetitions = 1, 3, 3

    input_array = make_tensor(shape, dtype)
    transposed = input_array.transpose(2, 1, 0)

    cases: list[tuple[str, Callable[[], object]]] = [
        ("reduction_sum_all", lambda: np.sum(input_array)),
        ("reduction_mean_all", lambda: np.mean(input_array)),
        ("reduction_variance_all", lambda: np.var(input_array, ddof=0)),
        ("reduction_stddev_all", lambda: np.std(input_array, ddof=0)),
        ("reduction_min_all", lambda: np.min(input_array)),
        ("reduction_max_all", lambda: np.max(input_array)),
        ("reduction_sum_axis2", lambda: np.sum(input_array, axis=2)),
        ("reduction_mean_axis2", lambda: np.mean(input_array, axis=2)),
        ("reduction_variance_axis1", lambda: np.var(input_array, axis=1, ddof=0)),
        ("reduction_stddev_axis0", lambda: np.std(input_array, axis=0, ddof=0)),
        ("reduction_min_axis1", lambda: np.min(input_array, axis=1)),
        ("reduction_max_axis2", lambda: np.max(input_array, axis=2)),
        ("reduction_sum_transposed_axis1", lambda: np.sum(transposed, axis=1)),
        ("reduction_mean_transposed_axis0", lambda: np.mean(transposed, axis=0)),
    ]

    for label, function in cases:
        measure(
            f"{dtype_name} {label}",
            warmups,
            rounds,
            repetitions,
            function,
            sink,
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("quick", "full"), default="quick")
    args = parser.parse_args()

    print(
        f"NumPy reductions benchmark profile={args.profile} "
        f"warmups={2 if args.profile == 'full' else 1} "
        f"rounds={5 if args.profile == 'full' else 3} "
        f"repetitions={9 if args.profile == 'full' else 3}; "
        "operation plus output allocation timed; checksum outside timed interval"
    )
    print(
        f"environment python={sys.version.split()[0]} numpy={np.__version__} "
        f"platform={platform.platform()} machine={platform.machine()} "
        "threads=1"
    )

    sink = [0.0]
    suite_start = time.perf_counter()
    print("=== REDUCTIONS ===", flush=True)
    run_reductions("float32", np.dtype(np.float32), args.profile, sink)
    run_reductions("float64", np.dtype(np.float64), args.profile, sink)
    elapsed = time.perf_counter() - suite_start
    print(f"sink={sink[0]:.12f} total_seconds={elapsed:.9f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
