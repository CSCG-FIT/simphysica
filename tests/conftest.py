"""Skip CUDA cases on hosts without a CUDA device.

A test needs CUDA when it carries the ``gpu`` marker or one of its
parameters names a CUDA device (``"cuda:0"``, alone or inside a tuple), so
``["cpu", "cuda:0"]`` parametrizations keep their CPU cases and skip the
CUDA ones instead of failing with "Invalid device identifier".
"""

import pytest


def _names_cuda(value) -> bool:
    if isinstance(value, str):
        return value.startswith("cuda")
    if isinstance(value, (tuple, list)):
        return any(_names_cuda(item) for item in value)
    return False


def _needs_cuda(item) -> bool:
    if item.get_closest_marker("gpu") is not None:
        return True
    callspec = getattr(item, "callspec", None)
    return callspec is not None and any(
        _names_cuda(value) for value in callspec.params.values()
    )


def pytest_collection_modifyitems(config, items):
    cuda_items = [item for item in items if _needs_cuda(item)]
    if not cuda_items:
        return
    try:
        import warp as wp

        available = wp.is_cuda_available()
    except ImportError:
        available = False
    if available:
        return
    skip = pytest.mark.skip(reason="requires a CUDA device")
    for item in cuda_items:
        item.add_marker(skip)
