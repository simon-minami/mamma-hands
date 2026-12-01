"""Mild label-consistent augmentation, shared by the two pilot training modes."""
import math
import torch
from torch.nn import functional as F
from .transforms import normalize_images

PILOT_AUGMENTATION=dict(rotation_degrees=15.,scale_range=[.9,1.1],translation_fraction=.02,geometry_probability=.6,brightness=.15,contrast=.15,color_gain=.1,photometric_probability=.8,flips=False,synthetic_occlusion=False)

def affine_batch(batch,linear,translation):
    """Apply a forward transform in pixel-center normalized coordinates.

    linear is [B,2,2]; translation is [B,2] in grid_sample's [-1,1] units.
    Labels use 2*x/W-1, so add/subtract 1/W for align_corners=False centers.
    Visibility does not change under a 2D image warp; validity does change at borders.
    """
    result=dict(batch);image=batch['image'];B,_,H,W=image.shape
    mean=image.new_tensor([.485,.456,.406]).view(1,3,1,1);std=image.new_tensor([.229,.224,.225]).view(1,3,1,1)
    rgb=image*std+mean;inverse=torch.linalg.inv(linear)
    theta=torch.cat([inverse,-(inverse@translation[...,None])],-1)
    grid=F.affine_grid(theta,image.shape,align_corners=False)
    result['image']=normalize_images(F.grid_sample(rgb,grid,align_corners=False,padding_mode='zeros'))
    offset=image.new_tensor([1/W,1/H]);coordinates=(batch['coordinates']+offset)@linear.transpose(1,2)+translation[:,None]-offset
    inside=(coordinates>=-1).all(-1)&(coordinates<1).all(-1)
    result.update(coordinates=coordinates,coordinate_valid=batch['coordinate_valid']&inside,visibility_valid=batch['visibility_valid']&inside)
    return result

def augment_batch(batch,seed):
    image=batch['image'];B=image.shape[0];g=torch.Generator(device=image.device).manual_seed(seed)
    def rand(*shape):return torch.rand(shape,device=image.device,generator=g)
    active=rand(B)<.6;angle=(rand(B)*2-1)*math.radians(15)*active;scale=torch.where(active,.9+.2*rand(B),torch.ones(B,device=image.device));translation=(rand(B,2)*2-1)*.04*active[:,None]
    co=angle.cos()*scale;si=angle.sin()*scale;linear=torch.stack([co,-si,si,co],-1).reshape(B,2,2)
    result=dict(batch);mean=image.new_tensor([.485,.456,.406]).view(1,3,1,1);std=image.new_tensor([.229,.224,.225]).view(1,3,1,1);rgb=image*std+mean
    photo=(rand(B,1,1,1)<.8);brightness=1+(rand(B,1,1,1)*2-1)*.15*photo;contrast=1+(rand(B,1,1,1)*2-1)*.15*photo;gain=1+(rand(B,3,1,1)*2-1)*.1*photo
    center=rgb.mean((2,3),keepdim=True);rgb=((rgb-center)*contrast+center)*brightness*gain;result['image']=normalize_images(rgb.clamp(0,1))
    return affine_batch(result,linear,translation)
