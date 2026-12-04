"""Initialize RWKV projections from the content branch of MLA."""

import torch
from torch import nn
from transformers.models.rwkv.modeling_rwkv import RwkvAttention

from ..utils.protocols import ArchitectureSpec, BlockSurgeon, SurgeryState


class MLA2RWKVSurgeon(BlockSurgeon[nn.Module, RwkvAttention, RwkvAttention]):
    """Expand MLA latent K/V matrices, retaining progress for unresolved controls.

    The source can expose separate w_uk/w_uv linear maps or an interleaved
    kv_b_proj with qk_nope_head_dim and v_head_dim, as in DeepSeek MLA.
    """

    def __init__(self, config, *, layer_idx=0):
        self.config = config
        self.layer_idx = layer_idx

    def step0_load_architecture(self, source):
        target = RwkvAttention(self.config, self.layer_idx).to(next(source.parameters()))
        return ArchitectureSpec(type(source), target, getattr(source, "config", None), self.config)

    @torch.no_grad()
    def step1_math_init(self, source, spec, calibration=None):
        target = spec.target
        for parameter in target.parameters():
            parameter.zero_()
        down = source.kv_a_proj_with_mqa.weight.float()
        if hasattr(source, "w_uk"):
            uk, uv = source.w_uk.weight.float(), source.w_uv.weight.float()
        else:
            packed = source.kv_b_proj.weight.float().unflatten(
                0, (-1, source.qk_nope_head_dim + source.v_head_dim)
            )
            uk, uv = [
                part.flatten(0, 1)
                for part in packed.split((source.qk_nope_head_dim, source.v_head_dim), dim=1)
            ]
        latent = down[: uk.shape[-1]]
        q_proj = getattr(source, "q_proj", None)
        q = q_proj.weight if q_proj is not None else source.q_b_proj.weight @ source.q_a_proj.weight
        if hasattr(source, "qk_nope_head_dim"):
            head_count = uk.shape[0] // source.qk_nope_head_dim
            q = q.unflatten(0, (head_count, -1))[:, : source.qk_nope_head_dim].flatten(0, 1)
        assignments = {
            "r_proj.weight": q,
            "k_proj.weight": uk @ latent,
            "v_proj.weight": uv @ latent,
            "o_proj.weight": source.o_proj.weight,
        }
        assigned = set()
        for name, value in assignments.items():
            parameter = target.get_parameter(name)
            if parameter.shape == value.shape:
                parameter.copy_(value)
                assigned.add(name)
        return SurgeryState(target, assigned)
