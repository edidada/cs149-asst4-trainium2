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

    summary = {
        "suite": args.suite,
        "simulator": "nki.simulate_kernel (CPU, not Trainium hardware)",
        "cases": results,
        "passed_cases": len(results) - failures,
        "total_cases": len(results),
        "all_passed": failures == 0,
    }
    if args.summary_json is not None:
        args.summary_json.parent.mkdir(parents=True, exist_ok=True)
        args.summary_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"SIMULATION_CONV2D_{'OK' if failures == 0 else 'FAILED'} "
        f"cases={len(results)} failures={failures}",
        flush=True,
    )
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
