"""Small helpers shared across modules."""

from itertools import chain
from typing import Any

import numpy as np
import torch
from torch import nn

from em_ray_tracer.constants import get_default_cdtype, get_default_dtype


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
