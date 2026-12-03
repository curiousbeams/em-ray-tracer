"""Small helpers shared across modules."""

from typing import Any

import torch
import numpy as np
from torch import nn

from em_ray_tracer.constants import DTYPE, CDTYPE


def as_parameter(value: Any) -> nn.Parameter:
    """A frozen float64 parameter. Opt in to optimization with ``component.learn(name)``."""
    if isinstance(value, torch.Tensor):
        tensor=value.detach()
    else :
        tensor=torch.as_tensor(np.asarray(value))
    tensor=tensor.to(CDTYPE if tensor.is_complex() else DTYPE)
    return nn.Parameter(tensor.clone(), requires_grad=False)
