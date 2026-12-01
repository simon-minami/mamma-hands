"""Strict ViTPose backbone loading; only spatial position embeddings are resized."""
from collections.abc import Mapping
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


def resize_position_embeddings(position, source_grid, target_grid):
    """Preserve the extra position slot; interpolate row-major (height, width)."""
    source_grid, target_grid = tuple(source_grid), tuple(target_grid)
    if len(source_grid) != 2 or len(target_grid) != 2 or min(*source_grid, *target_grid) <= 0:
        raise ValueError('Position grids must be positive (height, width) pairs')
    if position.ndim != 3 or position.shape[0] != 1 or position.shape[1] != 1 + source_grid[0]*source_grid[1]:
        raise ValueError(f'Position tensor {tuple(position.shape)} does not match source grid {source_grid} plus one slot')
    if source_grid == target_grid:
        return position
    patches = position[:, 1:].reshape(1, *source_grid, position.shape[-1]).permute(0, 3, 1, 2)
    patches = F.interpolate(patches.float(), size=target_grid, mode='bicubic', align_corners=False)
    patches = patches.permute(0, 2, 3, 1).reshape(1, -1, position.shape[-1]).to(position.dtype)
    return torch.cat((position[:, :1], patches), dim=1)


def load_vitpose_backbone(backbone: nn.Module, checkpoint, source_grid=(16, 12)):
    """Accept a ViTPose file or state mapping; reject partial/incompatible backbones.

    The standard ViTPose-B 256x192 checkpoint has a 16x12 spatial grid plus
    one extra position slot. A nonstandard checkpoint must specify its grid.
    Pose heads are ignored; every backbone parameter must match exactly.
    """
    if isinstance(checkpoint, (str, Path)):
        checkpoint = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if not isinstance(checkpoint, Mapping):
        raise TypeError('Checkpoint must contain a state dictionary')
    state = checkpoint.get('state_dict', checkpoint.get('model', checkpoint))
    if not isinstance(state, Mapping):
        raise TypeError('Checkpoint state_dict/model must be a mapping')
    state = {k.removeprefix('module.'): v for k, v in state.items()}
    if any(k.startswith('backbone.') for k in state):
        state = {k.removeprefix('backbone.'): v for k, v in state.items() if k.startswith('backbone.')}
    else:
        state = {k: v for k, v in state.items() if not k.startswith('keypoint_head.')}
    expected = backbone.state_dict()
    missing, extra = sorted(expected.keys() - state.keys()), sorted(state.keys() - expected.keys())
    if missing or extra:
        raise ValueError(f'Incompatible ViTPose backbone: missing={missing}, unexpected={extra}')
    state['pos_embed'] = resize_position_embeddings(
        state['pos_embed'], source_grid, backbone.patch_embed.patch_shape)
    bad = [k for k in expected if not isinstance(state[k], torch.Tensor) or state[k].shape != expected[k].shape]
    if bad:
        raise ValueError(f'ViTPose backbone shape mismatch: {bad}')
    backbone.load_state_dict(state, strict=True)
