"""Isotropic 2D Gaussian NLL and independent binary visibility supervision."""
import math

import torch
from torch import nn
from torch.nn import functional as F


class MammaHandsLoss(nn.Module):
    """Valid masks are [B,N] booleans, separate from visibility labels.

    Occluded points with valid GT still supervise coordinates. Explicit masks
    can exclude out-of-frame targets or unannotated scene occlusions. NLL omits
    the constant log(2*pi), and can be negative. Loss weights are explicit
    initial settings, not tuned hyperparameters. Sigma has a 1e-6 numerical
    floor in this loss. An optional cap applies only to the squared-error
    contribution, matching MAMMA; legacy callers retain the uncapped default.
    """
    def __init__(self, coordinate_weight=1., visibility_weight=1., residual_cap=None):
        super().__init__()
        self.coordinate_weight = coordinate_weight
        self.visibility_weight = visibility_weight
        if residual_cap is not None and residual_cap <= 0:
            raise ValueError("residual_cap must be positive or None")
        self.residual_cap = residual_cap

    def coordinate_terms(self, xy, coordinates, log_sigma):
        logs = log_sigma.float().clamp_min(math.log(1e-6))
        residual = .5 * (xy.float() - coordinates.float()).square().sum(-1) * torch.exp(-2*logs)
        capped = residual if self.residual_cap is None else residual.clamp_max(self.residual_cap)
        return capped + 2*logs, residual

    def forward(self, output, coordinates, visibility, *, coordinate_valid=None, visibility_valid=None):
        xy, log_sigma, logits = output['coordinates'], output['log_sigma'], output['visibility_logits']
        if coordinates.shape != xy.shape or visibility.shape != logits.shape:
            raise ValueError('Targets must match coordinates [B,N,2] and visibility [B,N,1]')
        shape = xy.shape[:-1]
        def valid(mask):
            if mask is None:
                return torch.ones(shape, dtype=torch.bool, device=xy.device)
            if mask.shape != shape or mask.dtype != torch.bool:
                raise ValueError('Validity masks must be boolean [B,N]')
            return mask
        cv, vv = valid(coordinate_valid), valid(visibility_valid)
        if cv.any():
            terms, _ = self.coordinate_terms(xy[cv], coordinates[cv], log_sigma[..., 0][cv])
            nll = terms.mean()
        else:
            nll = xy.sum()*0 + log_sigma.sum()*0
        if vv.any():
            bce = F.binary_cross_entropy_with_logits(logits[vv].float(), visibility[vv].float())
        else:
            bce = logits.sum()*0
        return dict(loss=self.coordinate_weight*nll + self.visibility_weight*bce,
                    coordinate_nll=nll, visibility_bce=bce)
