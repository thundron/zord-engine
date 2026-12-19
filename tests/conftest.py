"""Keep the shared test process from accumulating idle MLX device buffers."""

import sys

import pytest


@pytest.fixture(scope="session", autouse=True)
def _bound_mlx_free_cache():
    # Model tests use tiny weights, but the default allocator keeps freed
    # buffers from hundreds of incompatible fixtures until system pressure.
    # Benchmark subprocesses keep their normal allocator settings.
    mx = sys.modules.get("mlx.core")
    if mx is None:
        yield
        return
    previous = mx.set_cache_limit(0)
    try:
        yield
    finally:
        mx.set_cache_limit(previous)
