#!/usr/bin/env python3
"""Independent CPU-simulator correctness check for the Part 1 transpose kernel.

This uses the Neuron compiler's CPU simulator, not Trainium hardware or the
course's device benchmark/profiler. It validates numerical correctness and
output shape/dtype for the dimensions listed in the assignment, plus one
float16 case.
"""

from pathlib import Path
import sys
import time

import numpy as np
import neuronxcc.nki as nki

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "part1"))
from kernels import matrix_transpose  # noqa: E402


def main() -> int:
    cases = [
        (128, 128, np.float32),
        (128, 256, np.float32),
        (256, 128, np.float32),
        (384, 640, np.float32),
        (1024, 1024, np.float32),
        (4096, 4096, np.float32),
        (128, 256, np.float16),
    ]
    rng = np.random.default_rng(20261217)
    failures = 0
    for rows, cols, dtype in cases:
        x = rng.random((rows, cols), dtype=np.float32).astype(dtype)
        expected = x.T
        started = time.perf_counter()
        out = nki.simulate_kernel(matrix_transpose, x)
        elapsed = time.perf_counter() - started
        shape_ok = out.shape == (cols, rows)
        dtype_ok = out.dtype == x.dtype
        exact = np.array_equal(out, expected)
        max_abs = (
            float(np.max(np.abs(out.astype(np.float64) - expected.astype(np.float64))))
            if out.size
            else 0.0
        )
        ok = shape_ok and dtype_ok and exact
        if not ok:
            failures += 1
        print(
            f"{'PASS' if ok else 'FAIL'} matrix_transpose "
            f"shape=({rows},{cols}) dtype={x.dtype} out_shape={out.shape} "
            f"out_dtype={out.dtype} exact={exact} max_abs_diff={max_abs} "
            f"sim_seconds={elapsed:.3f}",
            flush=True,
        )
    print(
        f"SIMULATION_TRANSPOSE_{'OK' if failures == 0 else 'FAILED'} "
        f"cases={len(cases)} failures={failures}",
        flush=True,
    )
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
