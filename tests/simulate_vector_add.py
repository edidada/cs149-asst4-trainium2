#!/usr/bin/env python3
"""Independent CPU-simulator checks for the Part 1 vector-add kernels.

The final kernels in part1/kernels.py are checked at the assignment's vector
sizes. Separate local kernel variants reproduce the starter/experiment
configurations (ROW_CHUNK=1/256, FREE_DIM=2/1000/2000) so those behaviors are
also documented without modifying the course benchmark or harness.

This runs on the NKI CPU simulator only; it is not Trainium device execution,
profiling, or latency measurement.
"""

import argparse
import json
from pathlib import Path
import re
import sys
import time

import numpy as np
import neuronxcc.nki as nki
import neuronxcc.nki.isa as nisa
import neuronxcc.nki.language as nl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "part1"))
from kernels import (  # noqa: E402
    vector_add_naive,
    vector_add_stream,
    vector_add_tiled,
)


def make_tiled(row_chunk):
    """Independent copy of the tiled starter kernel for parameter experiments."""

    @nki.compiler.skip_middle_end_transformations
    @nki.jit
    def variant(a_vec, b_vec):
        out = nl.ndarray(shape=a_vec.shape, dtype=a_vec.dtype, buffer=nl.hbm)
        M = a_vec.shape[0]
        for m in nl.affine_range(M // row_chunk):
            a_tile = nl.ndarray((row_chunk, 1), dtype=a_vec.dtype, buffer=nl.sbuf)
            b_tile = nl.ndarray((row_chunk, 1), dtype=b_vec.dtype, buffer=nl.sbuf)
            nisa.dma_copy(src=a_vec[m * row_chunk : (m + 1) * row_chunk], dst=a_tile)
            nisa.dma_copy(src=b_vec[m * row_chunk : (m + 1) * row_chunk], dst=b_tile)
            res = nisa.tensor_scalar(a_tile, nl.add, b_tile)
            nisa.dma_copy(src=res, dst=out[m * row_chunk : (m + 1) * row_chunk])
        return out

    return variant


def make_stream(free_dim):
    """Independent copy of the streaming starter kernel for parameter studies."""

    @nki.compiler.skip_middle_end_transformations
    @nki.jit
    def variant(a_vec, b_vec):
        M = a_vec.shape[0]
        partition_dim = 128
        a_vec_re = a_vec.reshape((partition_dim, M // partition_dim))
        b_vec_re = b_vec.reshape((partition_dim, M // partition_dim))
        out = nl.ndarray(shape=a_vec_re.shape, dtype=a_vec_re.dtype, buffer=nl.hbm)
        for m in nl.affine_range(M // (partition_dim * free_dim)):
            a_tile = nl.ndarray(
                (partition_dim, free_dim), dtype=a_vec.dtype, buffer=nl.sbuf
            )
            b_tile = nl.ndarray(
                (partition_dim, free_dim), dtype=b_vec.dtype, buffer=nl.sbuf
            )
            nisa.dma_copy(
                src=a_vec_re[:, m * free_dim : (m + 1) * free_dim], dst=a_tile
            )
            nisa.dma_copy(
                src=b_vec_re[:, m * free_dim : (m + 1) * free_dim], dst=b_tile
            )
            res = nisa.tensor_tensor(a_tile, b_tile, op=nl.add)
            nisa.dma_copy(src=res, dst=out[:, m * free_dim : (m + 1) * free_dim])
        return out.reshape(a_vec.shape)

    return variant


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary-json", type=Path, default=None)
    args = parser.parse_args()
    source = (ROOT / "part1" / "kernels.py").read_text(encoding="utf-8")
    config_ok = bool(re.search(r"\bROW_CHUNK\s*=\s*128\b", source)) and bool(
        re.search(r"\bFREE_DIM\s*=\s*200\b", source)
    )
    print(
        f"{'PASS' if config_ok else 'FAIL'} final_kernels.py "
        f"ROW_CHUNK=128 FREE_DIM=200",
        flush=True,
    )

    rng = np.random.default_rng(20261217)
    cases = [
        # (name, group, kernel_factory, n, dtype, expected_error_substring)
        (
            "final naive 128 float32",
            "final",
            lambda: vector_add_naive,
            128,
            np.float32,
            None,
        ),
        (
            "final naive 128 float16",
            "final",
            lambda: vector_add_naive,
            128,
            np.float16,
            None,
        ),
        (
            "final tiled ROW_CHUNK=128 n=25600",
            "final",
            lambda: vector_add_tiled,
            25600,
            np.float32,
            None,
        ),
        (
            "final stream FREE_DIM=200 n=25600",
            "final",
            lambda: vector_add_stream,
            25600,
            np.float32,
            None,
        ),
        (
            "final stream FREE_DIM=200 n=256000",
            "final",
            lambda: vector_add_stream,
            256000,
            np.float32,
            None,
        ),
        (
            "starter tiled ROW_CHUNK=1 n=25600",
            "experiment",
            lambda: make_tiled(1),
            25600,
            np.float32,
            None,
        ),
        (
            "tiled ROW_CHUNK=256 n=25600 (expected partition-limit error)",
            "experiment",
            lambda: make_tiled(256),
            25600,
            np.float32,
            "number of partitions 256 exceed architecture limitation of 128",
        ),
        (
            "starter stream FREE_DIM=2 n=25600",
            "experiment",
            lambda: make_stream(2),
            25600,
            np.float32,
            None,
        ),
        (
            "starter stream FREE_DIM=2 n=256000",
            "experiment",
            lambda: make_stream(2),
            256000,
            np.float32,
            None,
        ),
        (
            "stream FREE_DIM=1000 n=256000",
            "experiment",
            lambda: make_stream(1000),
            256000,
            np.float32,
            None,
        ),
        (
            "stream FREE_DIM=2000 n=256000",
            "experiment",
            lambda: make_stream(2000),
            256000,
            np.float32,
            None,
        ),
    ]

    results = []
    failures = 0 if config_ok else 1
    for name, group, factory, n, dtype, expected_error in cases:
        kernel = factory()
        a = rng.random(n, dtype=np.float32).astype(dtype)
        b = rng.random(n, dtype=np.float32).astype(dtype)
        started = time.perf_counter()
        error = None
        try:
            out = nki.simulate_kernel(kernel, a, b)
        except Exception as exc:  # expected for the partition-limit case
            error = f"{type(exc).__name__}: {exc}"
            out = None
        elapsed = time.perf_counter() - started
        if expected_error is not None:
            passed = error is not None and expected_error in error
            result = {
                "name": name,
                "group": group,
                "n": n,
                "dtype": str(np.dtype(dtype)),
                "expected_error": expected_error,
                "passed": passed,
                "error": error,
                "sim_seconds": round(elapsed, 3),
            }
            print(
                f"{'PASS' if passed else 'FAIL'} {name} expected_error="
                f"{expected_error!r} actual_error={error!r} "
                f"sim_seconds={elapsed:.3f}",
                flush=True,
            )
        else:
            expected = (a + b).astype(dtype)
            exact = (
                out is not None
                and out.shape == expected.shape
                and out.dtype == expected.dtype
                and np.array_equal(out, expected)
            )
            max_abs = (
                float(
                    np.max(
                        np.abs(out.astype(np.float64) - expected.astype(np.float64))
                    )
                )
                if out is not None and out.size
                else 0.0
            )
            passed = exact and error is None
            result = {
                "name": name,
                "group": group,
                "n": n,
                "dtype": str(np.dtype(dtype)),
                "passed": passed,
                "error": error,
                "exact": exact,
                "max_abs_diff": max_abs,
                "out_shape": list(out.shape) if out is not None else None,
                "out_dtype": str(out.dtype) if out is not None else None,
                "sim_seconds": round(elapsed, 3),
            }
            print(
                f"{'PASS' if passed else 'FAIL'} {name} shape={out.shape if out is not None else None} "
                f"out_dtype={out.dtype if out is not None else None} "
                f"exact={exact} max_abs_diff={max_abs} error={error} "
                f"sim_seconds={elapsed:.3f}",
                flush=True,
            )
        if not passed:
            failures += 1
        results.append(result)

    summary = {
        "simulator": "nki.simulate_kernel (CPU, not Trainium hardware)",
        "final_kernel_config": {"ROW_CHUNK": 128, "FREE_DIM": 200},
        "final_config_verified": config_ok,
        "cases": results,
        "passed_cases": len(results) - failures,
        "total_cases": len(results),
        "all_passed": failures == 0,
    }
    if args.summary_json is not None:
        args.summary_json.parent.mkdir(parents=True, exist_ok=True)
        args.summary_json.write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
    print(
        f"SIMULATION_VECTOR_ADD_{'OK' if failures == 0 else 'FAILED'} "
        f"cases={len(results)} failures={failures}",
        flush=True,
    )
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
