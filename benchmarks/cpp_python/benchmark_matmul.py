#!/usr/bin/env python3
"""Differential CPU benchmark: RCC C++ matmul vs Python numerical libraries.

All backends receive the same deterministic float32 inputs. Imports are optional;
missing libraries are reported rather than silently replaced.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

# Request single-threaded CPU execution for the first controlled comparison.
for name in (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS",
):
    os.environ[name] = "1"
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")


def timed(fn, repeats: int):
    fn()  # warmup (also triggers JIT compilation where applicable)
    samples = []
    output = None
    for _ in range(repeats):
        start = time.perf_counter_ns()
        output = fn()
        if hasattr(output, "block_until_ready"):
            output.block_until_ready()
        elapsed = (time.perf_counter_ns() - start) / 1e6
        samples.append(elapsed)
    return output, {
        "median_ms": statistics.median(samples),
        "mean_ms": statistics.fmean(samples),
        "min_ms": min(samples),
        "p95_ms": sorted(samples)[math.ceil(0.95 * len(samples)) - 1],
    }


def load_backends():
    backends = []
    errors = {}

    try:
        import numpy as np
        backends.append(("NumPy", lambda a, b: np.matmul(a, b)))
    except Exception as exc:
        np = None
        errors["NumPy"] = repr(exc)

    if np is not None:
        try:
            from scipy.linalg.blas import sgemm
            backends.append(("SciPy sgemm", lambda a, b: sgemm(1.0, a, b)))
        except Exception as exc:
            errors["SciPy"] = repr(exc)

        try:
            import torch
            torch.set_num_threads(1)
            torch.set_num_interop_threads(1)
            def torch_matmul(a, b):
                ta = torch.from_numpy(a)
                tb = torch.from_numpy(b)
                return torch.matmul(ta, tb).numpy()
            backends.append(("PyTorch CPU", torch_matmul))
        except Exception as exc:
            errors["PyTorch"] = repr(exc)

        try:
            import jax
            import jax.numpy as jnp
            jax.config.update("jax_enable_x64", False)
            jax_matmul = jax.jit(lambda a, b: jnp.matmul(a, b))
            def run_jax(a, b):
                return jax_matmul(jnp.asarray(a), jnp.asarray(b))
            backends.append(("JAX JIT CPU", run_jax))
        except Exception as exc:
            errors["JAX"] = repr(exc)

        try:
            from numba import njit
            @njit
            def numba_matmul(a, b):
                n = a.shape[0]
                out = np.zeros((n, n), dtype=np.float32)
                for i in range(n):
                    for k in range(n):
                        value = a[i, k]
                        for j in range(n):
                            out[i, j] += value * b[k, j]
                return out
            backends.append(("Numba JIT", numba_matmul))
        except Exception as exc:
            errors["Numba"] = repr(exc)

    return np, backends, errors


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runner", required=True, type=Path,
                        help="Path to compiled rcc_matmul_runner executable")
    parser.add_argument("--sizes", default="32,64,128,192,256")
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--output", type=Path, default=Path("benchmark-results.json"))
    args = parser.parse_args()

    if not args.runner.is_file():
        parser.error(f"RCC runner not found: {args.runner}")
    if args.repeats < 3:
        parser.error("--repeats must be >= 3")

    np, backends, missing = load_backends()
    if np is None:
        print("ERROR: NumPy is required as the independent correctness oracle.", file=sys.stderr)
        return 2

    try:
        from threadpoolctl import threadpool_info, threadpool_limits
    except ImportError:
        print("ERROR: install threadpoolctl to verify effective BLAS thread limits.", file=sys.stderr)
        return 2

    # Apply the limit after all numerical libraries have been imported, then
    # inspect the live pools. Keep the controller alive for the whole benchmark.
    threadpool_controller = threadpool_limits(limits=1)
    active_threadpools = threadpool_info()
    over_limit = [pool for pool in active_threadpools if pool["num_threads"] != 1]
    if over_limit:
        raise RuntimeError(f"Could not enforce one thread in every pool: {over_limit}")

    report = {
        "schema": "rcc-cpp-python-matmul-benchmark-v1",
        "machine": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "thread_policy": "one thread enforced and verified with threadpoolctl",
            "threadpools": active_threadpools,
        },
        "missing_or_unavailable": missing,
        "results": [],
    }

    for n in [int(item) for item in args.sizes.split(",")]:
        if n < 1:
            raise ValueError("matrix sizes must be positive")
        rng = np.random.default_rng(20261218 + n)
        a = rng.uniform(-0.5, 0.5, (n, n)).astype(np.float32)
        b = rng.uniform(-0.5, 0.5, (n, n)).astype(np.float32)
        expected = np.matmul(a, b)
        repetitions = args.repeats

        with tempfile.TemporaryDirectory(prefix="rcc-bench-") as tmp:
            tmp = Path(tmp)
            input_path = tmp / "inputs.bin"
            output_path = tmp / "rcc-output.bin"
            np.concatenate((a.ravel(), b.ravel())).astype(np.float32).tofile(input_path)
            completed = subprocess.run(
                [str(args.runner.resolve()), str(n), str(input_path),
                 str(output_path), str(repetitions)],
                check=True, capture_output=True, text=True,
            )
            rcc_metrics = json.loads(completed.stdout.strip().splitlines()[-1])
            rcc_result = np.fromfile(output_path, dtype=np.float32).reshape(n, n)
            rcc_error = float(np.max(np.abs(rcc_result - expected)))
            rcc_rel = float(np.max(
                np.abs(rcc_result - expected) /
                np.maximum(np.abs(expected), 1e-6)
            ))
            rcc_metrics.update({
                "max_abs_error": rcc_error,
                "max_rel_error_floor_1e-6": rcc_rel,
                "correct": bool(np.allclose(rcc_result, expected, rtol=2e-4, atol=2e-4)),
            })
            row = {"n": n, "dtype": "float32", "repetitions": repetitions,
                   "rcc": rcc_metrics, "libraries": []}

            for name, fn in backends:
                try:
                    result, timing = timed(lambda: fn(a, b), repetitions)
                    result_np = np.asarray(result)
                    max_abs = float(np.max(np.abs(result_np - expected)))
                    max_rel = float(np.max(
                        np.abs(result_np - expected) /
                        np.maximum(np.abs(expected), 1e-6)
                    ))
                    elapsed = timing["median_ms"]
                    timing.update({
                        "backend": name,
                        "gflops": (2.0 * n * n * n) / (elapsed * 1e6),
                        "max_abs_error": max_abs,
                        "max_rel_error_floor_1e-6": max_rel,
                        "correct": bool(np.allclose(result_np, expected, rtol=2e-4, atol=2e-4)),
                    })
                    row["libraries"].append(timing)
                except Exception as exc:
                    row["libraries"].append({"backend": name, "error": repr(exc)})

            report["results"].append(row)
            print(f"\nn={n} float32 | RCC median/mean={rcc_metrics.get('median_ms', 0):.3f} ms "
                  f"| RCC max_abs={rcc_error:.3g} | RCC correct={rcc_metrics['correct']}")
            for item in row["libraries"]:
                if "error" in item:
                    print(f"  {item['backend']}: unavailable ({item['error']})")
                else:
                    print(f"  {item['backend']}: {item['median_ms']:.3f} ms "
                          f"| {item['gflops']:.3f} GFLOP/s | "
                          f"max_abs={item['max_abs_error']:.3g} | correct={item['correct']}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nReport saved to: {args.output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
