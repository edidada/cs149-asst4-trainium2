#!/usr/bin/env python3
"""Independent CPU-simulator correctness check for the Part 2 fused kernel.

This calls the original course correctness helper from test_harness.py with its
built-in simulator wrapper, covering the official smaller/larger image cases
without modifying the original harness. It validates CPU-simulated numerical
correctness only, not Trainium performance or profiling.
"""

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "part2"))
import test_harness as th  # noqa: E402


def reference_conv_float64(X, W, bias, pool_size):
    """Independent NumPy reference used only for the extra float16 dtype check."""
    b, c, h, w = X.shape
    o, _, kh, kw = W.shape
    oh = h - kh + 1
    ow = w - kw + 1
    acc = np.zeros((b, o, oh, ow), dtype=np.float64)
    x64 = X.astype(np.float64)
    w64 = W.astype(np.float64)
    for fh in range(kh):
        for fw in range(kw):
            acc += np.einsum(
                "bchw,oc->bohw",
                x64[:, :, fh : fh + oh, fw : fw + ow],
                w64[:, :, fh, fw],
                optimize=True,
            )
    acc += bias.astype(np.float64).reshape(1, -1, 1, 1)
    if pool_size > 1:
        acc = acc.reshape(
            b, o, oh // pool_size, pool_size, ow // pool_size, pool_size
        ).max(axis=(3, 5))
    return acc


OFFICIAL_CASES = [
    {
        "label": "smaller, no bias, no maxpool",
        "use_larger_images": False,
        "use_bias": False,
        "use_maxpool": False,
    },
    {
        "label": "larger, no bias, no maxpool",
        "use_larger_images": True,
        "use_bias": False,
        "use_maxpool": False,
    },
    {
        "label": "larger + bias, no maxpool",
        "use_larger_images": True,
        "use_bias": True,
        "use_maxpool": False,
    },
    {
        "label": "larger + bias + maxpool",
        "use_larger_images": True,
        "use_bias": True,
        "use_maxpool": True,
    },
]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--suite",
        choices=("small", "full"),
        default="full",
        help="Run the smaller-image case only or all four official correctness cases",
    )
    parser.add_argument("--summary-json", type=Path, default=None)
    args = parser.parse_args()

    cases = OFFICIAL_CASES[:1] if args.suite == "small" else OFFICIAL_CASES
    np.random.seed(42)
    simulated_kernel = th.simulate_kernel_wrapper(th.conv2d)
    results = []
    failures = 0
    for index, case in enumerate(cases):
        label = case["label"]
        kwargs = {key: value for key, value in case.items() if key != "label"}
        print(f"START case={index} {label}", flush=True)
        started = time.perf_counter()
        passed = bool(
            th.test_correctness_conv2d_kernel(
                simulated_kernel,
                simulate=True,
                **kwargs,
            )
        )
        elapsed = time.perf_counter() - started
        if not passed:
            failures += 1
        results.append(
            {
                "index": index,
                "label": label,
                "passed": passed,
                "sim_seconds": round(elapsed, 3),
                **kwargs,
            }
        )
        print(
            f"RESULT case={index} label='{label}' passed={passed} "
            f"sim_seconds={elapsed:.3f}",
            flush=True,
        )

    extra_results = []
    rng = np.random.default_rng(20261217)
    x = rng.random((1, 256, 16, 8), dtype=np.float32).astype(np.float16)
    w = rng.random((256, 256, 3, 3), dtype=np.float32).astype(np.float16)
    bias = rng.random((256,), dtype=np.float32).astype(np.float16)
    for pool_size in (1, 2):
        print(f"START extra float16 pool_size={pool_size}", flush=True)
        started = time.perf_counter()
        out = th.nki.simulate_kernel(
            th.conv2d, x, w, bias, pool_size=pool_size
        )
        elapsed = time.perf_counter() - started
        ref = reference_conv_float64(x, w, bias, pool_size).astype(np.float16)
        max_abs_diff = float(
            np.max(np.abs(out.astype(np.float32) - ref.astype(np.float32)))
        )
        passed = (
            out.shape == ref.shape
            and out.dtype == np.float16
            and np.allclose(
                out.astype(np.float32),
                ref.astype(np.float32),
                rtol=1e-2,
                atol=1.0,
            )
        )
        if not passed:
            failures += 1
        extra_results.append(
            {
                "label": f"extra float16 pool_size={pool_size}",
                "pool_size": pool_size,
                "passed": passed,
                "sim_seconds": round(elapsed, 3),
                "max_abs_diff": max_abs_diff,
                "shape": list(out.shape),
                "dtype": str(out.dtype),
            }
        )
        print(
            f"RESULT extra float16 pool_size={pool_size} passed={passed} "
            f"shape={out.shape} dtype={out.dtype} max_abs_diff={max_abs_diff} "
            f"sim_seconds={elapsed:.3f}",
            flush=True,
        )

    summary = {
        "suite": args.suite,
        "simulator": "nki.simulate_kernel (CPU, not Trainium hardware)",
        "cases": results,
        "extra_float16_cases": extra_results,
        "passed_cases": len(results) + len(extra_results) - failures,
        "total_cases": len(results) + len(extra_results),
        "all_passed": failures == 0,
    }
    if args.summary_json is not None:
        args.summary_json.parent.mkdir(parents=True, exist_ok=True)
        args.summary_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"SIMULATION_CONV2D_{'OK' if failures == 0 else 'FAILED'} "
        f"cases={len(results) + len(extra_results)} failures={failures}",
        flush=True,
    )
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
