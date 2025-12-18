import functools
from typing import Optional, Tuple

import torch

from .jit.routing import gen_routing_module
from .utils import register_custom_op, register_fake_op


@functools.cache
def get_routing_module():
    return gen_routing_module().build_and_load()


@register_custom_op(
    "flashinfer::routing_flash", mutates_args=("topk_weights", "topk_indices")
)
def _routing_flash(
    input: torch.Tensor,
    correction_bias: torch.Tensor,
    topk_indices: torch.Tensor,
    topk_weights: torch.Tensor,
    num_experts_real: int,
    scaling_factor: float,
    renorm: bool = False
) -> None:
    get_routing_module().softmax_topk_flash(
        input,
        correction_bias,
        topk_indices,
        topk_weights,
        num_experts_real,
        scaling_factor,
        renorm
    )


@register_fake_op("flashinfer::routing_flash")
def _fake_routing_flash(
    input: torch.Tensor,
    correction_bias: torch.Tensor,
    topk_indices: torch.Tensor,
    topk_weights: torch.Tensor,
    num_experts_real: int,
    scaling_factor: float,
    renorm: bool = False
) -> None:
    pass


def routing_flash(
    input: torch.Tensor,
    correction_bias: torch.Tensor,
    topk_indices: torch.Tensor,
    topk_weights: torch.Tensor,
    num_experts_real: int,
    scaling_factor: float,
    renorm: bool = False
):
    _routing_flash(
        input,
        correction_bias,
        topk_indices,
        topk_weights,
        num_experts_real,
        scaling_factor,
        renorm
    )
