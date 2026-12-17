#!/usr/bin/env python3
"""Offline Neuron compiler checks for the Part 2 fused kernel targeting trn2.

On a CPU-only runner this uses nki.baremetal(..., save_neff_name=...) with
NEURON_PLATFORM_TARGET_OVERRIDE=trn2 to emit trn2 NEFF files for a small set
of input shapes. Because the Neuron runtime library (libnrt.so.1) is absent,
trying to launch the compiled wrapper raises OSError before any device
execution. Passing these checks verifies compiler acceptance and NEFF emission
only. It is not Trainium execution, numerical validation, profiling, or
timing; numerical correctness is covered separately by the CPU simulator.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

os.environ["NEURON_PLATFORM_TARGET_OVERRIDE"] = "trn2"
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "1")

import numpy as np  # noqa: E402
import neuronxcc  # noqa: E402
import neuronxcc.nki as nki  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "part2"))
from conv2d import fused_conv2d_maxpool  # noqa: E402


def compile_case(name, args, kwargs, neff_dir):
    neff = neff_dir / f"{name}.neff"
    if neff.exists():
        neff.unlink()
    kernel = fused_conv2d_maxpool
    target = getattr(kernel, "platform_target", None)
    fallback = getattr(kernel, "_platform_target_is_fallback", None)
    launch_error = None
    started = time.perf_counter()
    try:
        compiled = nki.baremetal(kernel, save_neff_name=str(neff))
        target = getattr(compiled, "platform_target", target)
        try:
            compiled(*args, **kwargs)
            launch_error = None
        except Exception as exc:  # expected OSError from missing libnrt
            launch_error = f"{type(exc).__name__}: {exc}"
    except Exception as exc:
        launch_error = f"wrapper {type(exc).__name__}: {exc}"
    elapsed = time.perf_counter() - started
    neff_exists = neff.exists() and neff.stat().st_size > 0
    neff_info = {"exists": neff_exists}
    if neff_exists:
        data = neff.read_bytes()
        neff_info.update(
            {
                "size": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
            }
        )
    no_runtime = launch_error is not None and "libnrt.so.1" in launch_error
    passed = bool(
        neff_exists
        and no_runtime
        and target == "trn2"
        and fallback is False
    )
    result = {
        "name": name,
        "passed": passed,
        "platform_target": target,
        "platform_target_is_fallback": fallback,
        "neff": neff_info,
        "launch_error": launch_error,
        "compile_only_no_runtime": no_runtime,
        "seconds": round(elapsed, 3),
    }
    print(
        f"{'PASS' if passed else 'FAIL'} compile {name} target={target} "
        f"fallback={fallback} neff={neff_info} "
        f"no_runtime={no_runtime} error={launch_error!r} "
        f"seconds={elapsed:.3f}",
        flush=True,
    )
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary-json", type=Path, default=None)
    parser.add_argument(
        "--neff-dir",
        type=Path,
        default=ROOT / "artifacts" / "trn2_offline",
    )
    args = parser.parse_args()
    # neuronx-cc resolves --output relative to its temporary working directory,
    # so the NEFF output path must be absolute.
    args.neff_dir = args.neff_dir.resolve()
    args.neff_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(20261217)
    x_fp32 = rng.random((4, 128, 32, 16), dtype=np.float32)
    w_fp32 = rng.random((128, 128, 3, 3), dtype=np.float32)
    b_fp32 = rng.random(128, dtype=np.float32)
    x_fp16 = rng.random((1, 256, 16, 8), dtype=np.float32).astype(np.float16)
    w_fp16 = rng.random((256, 256, 3, 3), dtype=np.float32).astype(np.float16)
    b_fp16 = rng.random(256, dtype=np.float32).astype(np.float16)

    cases = [
        (
            "conv2d_fp32_b4_128_32x16_pool1",
            [x_fp32, w_fp32, b_fp32],
            {"pool_size": 1},
        ),
        (
            "conv2d_fp32_b4_128_32x16_pool2",
            [x_fp32, w_fp32, b_fp32],
            {"pool_size": 2},
        ),
        (
            "conv2d_fp16_b1_256_16x8_pool1",
            [x_fp16, w_fp16, b_fp16],
            {"pool_size": 1},
        ),
        (
            "conv2d_fp16_b1_256_16x8_pool2",
            [x_fp16, w_fp16, b_fp16],
            {"pool_size": 2},
        ),
    ]

    results = []
    failures = 0
    for name, kernel_args, kernel_kwargs in cases:
        result = compile_case(
            name,
            kernel_args,
            kernel_kwargs,
            args.neff_dir,
        )
        if not result["passed"]:
            failures += 1
        results.append(result)

    summary = {
        "neuronxcc": getattr(neuronxcc, "__version__", None),
        "platform_target_override": os.environ.get(
            "NEURON_PLATFORM_TARGET_OVERRIDE"
        ),
        "note": (
            "Offline compilation to trn2 NEFF only for selected small shapes. "
            "Launch fails because libnrt.so.1 is absent on the CPU runner; no "
            "device execution, profiling, timing, or NEFF/NTFF capture was "
            "performed."
        ),
        "cases": results,
        "passed_cases": len(results) - failures,
        "total_cases": len(results),
        "all_passed": failures == 0,
    }
    if args.summary_json is not None:
        args.summary_json.parent.mkdir(parents=True, exist_ok=True)
        args.summary_json.write_text(
            json.dumps(summary, indent=2) + "\n",
            encoding="utf-8",
        )
    print(
        f"COMPILE_TRN2_PART2_{'OK' if failures == 0 else 'FAILED'} "
        f"cases={len(results)} failures={failures}",
        flush=True,
    )
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
