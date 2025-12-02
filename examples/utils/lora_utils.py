"""Utilities for sharing LoRA configs between task scripts."""
from __future__ import annotations

from compressai.layers.lora import LoRAConfig


def build_lora_config(args) -> LoRAConfig:
    """Return a LoRAConfig built from argparse-style attributes."""
    enabled = bool(getattr(args, 'LORA_ENABLED', False))
    rank = int(getattr(args, 'LORA_RANK', 0) or 0)
    if not enabled or rank <= 0:
        return LoRAConfig(enabled=False, rank=0)

    targets = getattr(args, 'LORA_TARGETS', ('attn_qkv', 'attn_proj', 'mlp_fc1', 'mlp_fc2'))
    if isinstance(targets, str):
        targets = (targets,)

    return LoRAConfig(
        enabled=True,
        rank=rank,
        alpha=float(getattr(args, 'LORA_ALPHA', rank)),
        dropout=float(getattr(args, 'LORA_DROPOUT', 0.0)),
        targets=tuple(t.lower() for t in targets),
    )
