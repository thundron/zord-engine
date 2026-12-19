"""Unified zord-engine command line; model dependencies are loaded on demand."""

from __future__ import annotations

import argparse
from importlib import import_module

from . import __version__


def _inference_main(module: str, argv: list[str] | None) -> None:
    try:
        command = import_module(f".{module}", __package__)
        command.main(argv)  # bench.main returns metrics for Python callers, not an exit code
    except ModuleNotFoundError as exc:
        if exc.name and exc.name.split(".", 1)[0] in {"mlx", "mlx_lm"}:
            raise SystemExit("This inference path requires MLX; install zord-engine[metal] or use --backend vulkan-native with a supported export or synthetic model.") from None
        raise


def serve_main(argv: list[str] | None = None) -> None:
    _inference_main("server", argv)


def bench_main(argv: list[str] | None = None) -> None:
    _inference_main("bench", argv)


def chat_main(argv: list[str] | None = None) -> None:
    _inference_main("chat", argv)


def quantize_main(argv: list[str] | None = None) -> None:
    from .exl3_quantizer import main

    main(argv)


def _vulkan_probe(vk) -> None:
    from time import perf_counter

    import numpy as np

    rng = np.random.default_rng(16)
    x = rng.integers(-8, 9, size=512).astype(np.float32) / 8
    matrix = rng.integers(-8, 9, size=(256, x.size)).astype(np.float32) / 8
    # These weights are exactly representable in BF16. No MLX dtype is needed.
    words = (matrix.view(np.uint32) >> 16).astype(np.uint16)
    bf16 = words[:, ::2].astype(np.uint32) | (words[:, 1::2].astype(np.uint32) << 16)
    scale = rng.integers(1, 9, size=x.size).astype(np.float32) / 8
    eps = 1e-6
    print("Vulkan probe (warm end-to-end latency, including transfers):")
    for name, run, args, expected, input_bytes in (
        ("gemv_bf16", vk.gemv_bf16, (x, bf16), matrix @ x, x.nbytes + bf16.nbytes),
        ("rmsnorm", vk.rmsnorm, (x, scale, eps), x * scale / np.sqrt(np.mean(x * x) + eps),
         x.nbytes + scale.nbytes),
    ):
        try:
            run(*args)  # Materialize the pipeline and buffers before timing.
            start = perf_counter()
            result = run(*args)
            elapsed_ms = (perf_counter() - start) * 1000
        except RuntimeError as exc:
            print(f"  {name}: failed ({exc})")
            continue
        matches = result.shape == expected.shape and np.allclose(result, expected, rtol=1e-5, atol=1e-6)
        status = "ok" if matches else "failed: output mismatch"
        bandwidth = (input_bytes + result.nbytes) / (max(elapsed_ms, 1e-9) * 1e6)
        print(f"  {name}: {status} ({elapsed_ms:.3f} ms, {bandwidth:.3f} GB/s effective payload)")


def _info_main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(prog="zord-engine info", description="Inspect optional native backends")
    parser.add_argument("--vulkan-probe", action="store_true", help="Run tiny Vulkan GEMV and RMSNorm checks")
    args = parser.parse_args(argv)
    from .vulkan_backend import VulkanBackend
    from .zig_io_backend import ZigIOBackend

    try:
        import mlx.core as mx

        metal = mx.metal.is_available()
    except (ImportError, OSError, RuntimeError):
        metal = False
    vk = VulkanBackend()
    device = vk.device_info() if vk.is_available() else None
    zig_io = ZigIOBackend().is_available()
    print(f"zord-engine {__version__}")
    print(f"Metal: {'available' if metal else 'unavailable'}")
    print(f"Vulkan: {device['device_name'] if device else 'unavailable'}")
    if device and "vendor_id" in device:
        print(f"  Vendor ID: 0x{device['vendor_id']:04x}, API: {device['api_version']}")
        sizes = " x ".join(map(str, device["max_workgroup_size"]))
        print(f"  Max workgroup size: {sizes}; max invocations: {device['max_workgroup_invocations']}")
        if "subgroup_size" in device:
            print(f"  Subgroup size: {device['subgroup_size']}")
        print(f"  Max shared memory: {device['max_shared_memory_bytes']:,} bytes")
        print(f"  Device-local heap capacity: {device['device_local_bytes']:,} bytes")
    elif device:
        print("  Device limits unavailable; rebuild zord_vk.")
    elif vk.unavailable_reason:
        print(f"  {vk.unavailable_reason}")
    print(f"Zig-IO: {'available' if zig_io else 'unavailable'}")
    print("Supported models: Qwen4-35B-A3B (qwen4_moe), DeepSeek-V4.1-Flash-1214 (deepseek_v4)")
    if args.vulkan_probe:
        if device:
            _vulkan_probe(vk)
        else:
            print("Vulkan probe: skipped (backend unavailable)")


def main(argv: list[str] | None = None) -> None:
    commands = {"chat": chat_main, "serve": serve_main, "bench": bench_main,
                "quantize": quantize_main, "info": _info_main}
    parser = argparse.ArgumentParser(prog="zord-engine", description="zord-engine inference and EXL3 tools")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("command", choices=tuple(commands), nargs="?")
    parser.add_argument("args", nargs=argparse.REMAINDER, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return
    commands[args.command](args.args)


if __name__ == "__main__":
    main()
