"""Tensor helpers; RGB crops and coordinates must share the same crop/flip."""
import torch


def normalize_images(rgb):
    """ImageNet normalization of floating RGB BCHW crops in [0, 1]."""
    if rgb.ndim != 4 or rgb.shape[1] != 3 or not rgb.is_floating_point():
        raise ValueError('Expected floating RGB [B,3,H,W] in [0,1]')
    mean = rgb.new_tensor([.485, .456, .406]).view(1, 3, 1, 1)
    std = rgb.new_tensor([.229, .224, .225]).view(1, 3, 1, 1)
    return (rgb - mean) / std


def pixels_to_normalized(xy, image_size=256):
    return 2 * xy / image_size - 1


def normalized_to_pixels(xy, image_size=256):
    return (xy + 1) * image_size / 2


def normalized_sigma_to_pixels(sigma, image_size=256):
    return sigma * image_size / 2
