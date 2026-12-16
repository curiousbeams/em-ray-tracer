"""Run the suite on another device or in float32.

    uv run pytest --device cuda           # everything on the GPU, float64
    uv run pytest --device mps            # Apple GPU: float32, which MPS needs
    uv run pytest --dtype float32         # float32 on the CPU

Tests build their tensors on torch's default device, so ``--device`` moves the whole suite.
Tests whose tolerances only float64 meets are marked ``float64`` and skipped in float32.
"""

import pytest
import torch

from em_ray_tracer.constants import set_default_dtype


def pytest_addoption(parser):
    parser.addoption("--device", default=None, help="torch default device: cpu, cuda or mps")
    parser.addoption(
        "--dtype",
        default=None,
        choices=("float32", "float64"),
        help="em_ray_tracer's default dtype (float64; float32 with --device mps)",
    )


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "float64: needs float64 precision; skipped when the suite runs in float32"
    )
    device = config.getoption("--device")
    dtype = config.getoption("--dtype") or ("float32" if device == "mps" else None)
    if dtype is not None:
        set_default_dtype(getattr(torch, dtype))
    if device is not None:
        torch.set_default_device(device)


def pytest_collection_modifyitems(config, items):
    from em_ray_tracer.constants import get_default_dtype

    if get_default_dtype() == torch.float64:
        return
    skip = pytest.mark.skip(reason="needs float64 precision")
    for item in items:
        if "float64" in item.keywords:
            item.add_marker(skip)


def pytest_report_header(config):
    from em_ray_tracer.constants import get_default_dtype

    return f"em_ray_tracer: device {torch.get_default_device()}, dtype {get_default_dtype()}"
