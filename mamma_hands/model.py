"""Single-hand MAMMA baseline; crops are independent across cameras and time."""
from contextlib import nullcontext
from dataclasses import dataclass, replace
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .checkpoint import load_vitpose_backbone
from .landmarks import MANO_FINGERTIP_FPS_128
from .reference import reference_classes


@dataclass(frozen=True)
class MammaHandsConfig:
    image_size: int = 256
    patch_size: int = 16
    num_landmarks: int = 64
    embed_dim: int = 768
    # ViTPose dimensions also preserve baseline RNG consumption for decoder init.
    encoder_depth: int = 12
    encoder_heads: int = 12
    encoder_drop_path: float = 0.3
    decoder_layers: int = 6
    decoder_heads: int = 8
    feedforward_dim: int = 2048
    dropout: float = 0.1
    freeze_encoder: bool = True
    encoder_kind: str = "vitpose"

    def __post_init__(self):
        if self.encoder_kind != 'vitpose':
            raise ValueError('Unknown encoder kind')
        if self.image_size != 256 or self.patch_size != 16:
            raise ValueError('This baseline expects 256x256 crops and 16x16 patches')
        if self.num_landmarks not in (64, 128):
            raise ValueError('Supported fixed landmark selections: 64 or 128')
        if min(self.embed_dim, self.encoder_heads, self.decoder_heads, self.encoder_depth,
               self.decoder_layers, self.feedforward_dim) <= 0:
            raise ValueError('Architecture dimensions must be positive')
        if self.embed_dim % self.encoder_heads or self.embed_dim % self.decoder_heads:
            raise ValueError('embed_dim must be divisible by both attention head counts')
        if not 0 <= self.dropout < 1 or not 0 <= self.encoder_drop_path < 1:
            raise ValueError('Dropout rates must be in [0, 1)')


class LandmarkMLP(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(dim, dim), nn.Linear(dim, dim), nn.Linear(dim, 3)])

    def forward(self, x):
        for layer in self.layers[:-1]:
            x = F.relu(layer(x))
        return self.layers[-1](x)


class LandmarkDecoder(nn.Module):
    """MAMMA's zero-content queries, post-norm GELU decoder, and shared heads."""
    def __init__(self, config, decoder_class, layer_class):
        super().__init__()
        self.query_embed = nn.Embedding(config.num_landmarks, config.embed_dim)
        layer = layer_class(config.embed_dim, config.decoder_heads, config.feedforward_dim,
                            config.dropout, activation='gelu', normalize_before=False)
        self.decoder_detr = decoder_class(layer, config.decoder_layers,
                                         nn.LayerNorm(config.embed_dim), return_intermediate=False)
        self.landmarks = LandmarkMLP(config.embed_dim)
        self.vis_prob = nn.Linear(config.embed_dim, 1)

    def forward(self, features, position):
        queries = self.query_embed.weight[:, None].expand(-1, features.shape[0], -1)
        memory = features.flatten(2).permute(2, 0, 1)
        decoded = self.decoder_detr(torch.zeros_like(queries), memory,
                                    pos=position[:, 1:].transpose(0, 1), query_pos=queries)
        tokens = decoded[-1].transpose(0, 1)
        values = self.landmarks(tokens)
        logits = self.vis_prob(tokens)
        return dict(coordinates=values[..., :2], log_sigma=values[..., 2:3],
                    sigma=values[..., 2:3].float().exp(),
                    visibility_logits=logits, visibility=logits.sigmoid())


class MammaHandsNet(nn.Module):
    """Input: ImageNet-normalized RGB [B,3,256,256], canonical right-hand crops.

    Outputs use fixed MANO vertex order, with coordinates in 2*x/W-1 units.
    Left-hand flipping/crop extraction and inverse transforms belong to the
    data pipeline. The network has no mask, contact, or multiview inputs.
    """
    def __init__(self, config=None, *, vitpose_checkpoint=None, source_grid=(16, 12),
                 allow_random_init=False, mamma_root=None):
        super().__init__()
        self.config = config or MammaHandsConfig()
        if vitpose_checkpoint is None and not allow_random_init:
            raise ValueError('Provide vitpose_checkpoint for the baseline. Use allow_random_init=True only for explicit random initialization or restoring a full model checkpoint.')
        root = Path(mamma_root) if mamma_root else Path(__file__).resolve().parents[1] / 'third_party/mamma'
        vit_class, decoder_class, layer_class = reference_classes(str(root.resolve()))
        c = self.config
        self.backbone = vit_class(img_size=(c.image_size, c.image_size), patch_size=c.patch_size,
                                  embed_dim=c.embed_dim, depth=c.encoder_depth, num_heads=c.encoder_heads,
                                  ratio=1, mlp_ratio=4, qkv_bias=True, drop_path_rate=c.encoder_drop_path)
        if vitpose_checkpoint is not None and c.encoder_kind == 'vitpose':
            load_vitpose_backbone(self.backbone, vitpose_checkpoint, source_grid)
        self.decoder = LandmarkDecoder(c, decoder_class, layer_class)
        self.feature_adapter = None
        self.register_buffer('landmark_vertex_ids', torch.tensor(MANO_FINGERTIP_FPS_128[:c.num_landmarks]), persistent=True)
        self.set_encoder_frozen(c.freeze_encoder)

    def set_encoder_frozen(self, frozen=True):
        """Enable the optional full-encoder fine-tuning experiment explicitly."""
        self.freeze_encoder = bool(frozen)
        self.config = replace(self.config, freeze_encoder=self.freeze_encoder)
        self.backbone.requires_grad_(not self.freeze_encoder)
        self.backbone.train(self.training and not self.freeze_encoder)

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_encoder:
            self.backbone.eval()
        return self

    def forward(self, images):
        if images.ndim != 4 or tuple(images.shape[1:]) != (3, self.config.image_size, self.config.image_size):
            raise ValueError('Expected RGB images of shape [B, 3, 256, 256]')
        if not images.is_floating_point():
            raise TypeError('Normalize floating RGB images before passing them to the model')
        with torch.no_grad() if self.freeze_encoder else nullcontext():
            features = self.backbone(images)
        return self.decode_features(features)

    def decode_features(self, features):
        position = self.backbone.pos_embed
        if self.feature_adapter is not None:
            features = self.feature_adapter(features.permute(0,2,3,1)).permute(0,3,1,2)
            # Shared W: K input = W(F+P)+b, V input = WF+b. Bias only once.
            position = F.linear(position, self.feature_adapter.weight, bias=None)
        return self.decoder(features, position)
