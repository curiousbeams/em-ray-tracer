"""Small helpers shared across modules."""

import os
import sys
import warnings
from collections.abc import Callable
from importlib import import_module
from itertools import chain
from typing import Any

import numpy as np
import torch
from torch import nn

from em_ray_tracer.constants import get_default_cdtype, get_default_dtype

# this package, and torch, whose decorators and optimizers call it back
_INSIDE = tuple(
    os.path.dirname(path) + os.sep for path in (os.path.dirname(__file__), torch.__file__)
)


def warn(message: str) -> None:
    """A ``UserWarning`` that names the line outside this package that led to it, however deep in
    the package it is given (``skip_file_prefixes`` of ``warnings.warn``, from Python 3.12 on)."""
    frame, level = sys._getframe(1), 2
    while frame is not None and frame.f_code.co_filename.startswith(_INSIDE):
        frame, level = frame.f_back, level + 1
    warnings.warn(message, stacklevel=level if frame is not None else 2)


def as_tensor(
    value: Any, dtype: torch.dtype | None = None, device: torch.device | str | None = None
) -> torch.Tensor:
    """``torch.as_tensor`` that leaves a tensor on its own device unless ``device`` is given.

    The plain call copies a tensor to torch's default device (``torch.set_default_device``),
    which would move a CPU-built system's data whenever another default is set."""
    if device is None and isinstance(value, torch.Tensor):
        device = value.device
    return torch.as_tensor(value, dtype=dtype, device=device)


def device_of(obj: Any) -> torch.device:
    """Where a tensor, or a module's first parameter or buffer, lives; torch's default device
    for anything else."""
    if isinstance(obj, torch.Tensor):
        return obj.device
    if isinstance(obj, nn.Module):
        for t in chain(obj.parameters(), obj.buffers()):
            return t.device
    return torch.get_default_device()


def as_parameter(value: Any) -> nn.Parameter:
    """A frozen parameter in the default dtype (``set_default_dtype``). Opt in to optimization
    with ``component.learn(name)``."""
    if isinstance(value, torch.Tensor):
        tensor = value.detach()
        tensor = tensor.to(get_default_cdtype() if tensor.is_complex() else get_default_dtype())
    else:
        array = np.asarray(value)  # cast on the way in: MPS can't hold the float64 numpy gives
        dtype = get_default_cdtype() if np.iscomplexobj(array) else get_default_dtype()
        tensor = torch.as_tensor(array, dtype=dtype)
    return nn.Parameter(tensor.clone(), requires_grad=False)


def plain(value: Any) -> Any:
    """``value`` for a config: tensors and arrays, also inside a sequence, as numbers and
    lists."""
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, (np.ndarray, np.generic)):
        return value.tolist()
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    return value


def function_name(function: Callable) -> str:
    """The name ``"module:function"`` by which a config refers to ``function``;
    :func:`function_from_name` finds it again."""
    name = f"{getattr(function, '__module__', None)}:{getattr(function, '__qualname__', None)}"
    try:
        found = function_from_name(name)
    except ValueError:
        found = None
    if found is not function:
        raise ValueError(
            f"A config refers to a function by its name, so {function!r} must be defined with "
            "def at the top level of a module: a lambda, or a function made inside another, "
            "can't be found again"
        )
    return name


def function_from_name(name: str) -> Callable:
    """The function that :func:`function_name` gave ``name``. This imports its module."""
    module, _, path = name.partition(":")
    try:
        found = import_module(module)
        for part in path.split("."):
            found = getattr(found, part)
    except (ImportError, AttributeError, ValueError) as error:
        raise ValueError(
            f"The config refers to a function {name!r} that can't be found: {error}"
        ) from error
    return found
