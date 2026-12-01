"""Independent-frame multiview MANO fitting; optional explicit regularization."""
from dataclasses import dataclass, asdict
from pathlib import Path
import pickle
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from .fitting_geometry import triangulate, rigid_alignment


@dataclass(frozen=True)
class FittingConfig:
    weighting: str = 'uncertainty_visibility'
    visibility_floor: float = .2
    sigma_floor_crop_px: float = 1.
    robust_scale: float = 8.
    shape_prior_weight: float = .0001
    pose_prior_weight: float = 0.
    robust_kind: str = 'geman_mcclure'
    stage_steps: tuple = (25,50,25)
    lbfgs_lr: float = 1.
    lbfgs_inner_steps: int = 20
    tolerance_grad: float = 1e-7
    tolerance_change: float = 1e-9
    early_stop_relative: float = 1e-6
    early_stop_patience: int = 3
    triangulation_threshold: float = 4.
    triangulation_min_views: int = 3
    triangulation_min_angle_deg: float = 2.
    alignment_scale_m: float = .01
    translation_parameter_scale_m: float = .1
    minimum_palm_landmarks: int = 3

    def __post_init__(self):
        if self.weighting not in ('uniform','uncertainty','uncertainty_visibility'):
            raise ValueError('Unknown weighting mode')
        if not 0<=self.visibility_floor<=1 or self.shape_prior_weight<0 or self.pose_prior_weight<0:
            raise ValueError('Invalid visibility floor or shape prior')
        if self.robust_kind not in ('geman_mcclure','cauchy'):
            raise ValueError('Unknown robust loss')
        positive=(self.sigma_floor_crop_px,self.robust_scale,self.lbfgs_lr,self.lbfgs_inner_steps,
                  self.triangulation_threshold,self.alignment_scale_m,self.early_stop_patience,self.translation_parameter_scale_m)
        if min(positive)<=0 or len(self.stage_steps)!=3 or min(self.stage_steps)<=0:
            raise ValueError('Invalid optimizer/loss configuration')
        if self.triangulation_min_views<2 or self.minimum_palm_landmarks<3:
            raise ValueError('Insufficient initialization constraints')


class LegacyChumpy:
    def __setstate__(self,state): self.__dict__.update(state)

class ModelUnpickler(pickle.Unpickler):
    def find_class(self,module,name):
        if module.startswith('chumpy'):return LegacyChumpy
        return super().find_class(module,name)


def load_mano(directory, side, device='cpu'):
    """Same licensed MANO assets/mean-pose convention as the target generator."""
    import smplx
    from smplx.utils import Struct
    if side not in ('left','right'): raise ValueError('Unknown side')
    path=Path(directory)/f'MANO_{side.upper()}.pkl'
    with path.open('rb') as f: data=ModelUnpickler(f,encoding='latin1').load()
    def array(value):
        if hasattr(value,'idxs'):return array(value.a).reshape(-1)[value.idxs].reshape(value.preferred_shape)
        if hasattr(value,'x'):return np.asarray(value.x)
        return np.asarray(value)
    data['shapedirs']=array(data['shapedirs'])
    model=smplx.MANO(str(path),data_struct=Struct(**data),is_rhand=side=='right',
                     use_pca=False,flat_hand_mean=False,num_betas=10,dtype=torch.float64)
    return model.to(device=device,dtype=torch.float64).requires_grad_(False).eval()


def prepare_weights(sigma, visibility, crop_sizes, valid, config):
    floor=np.asarray(crop_sizes)[:,None]/256*config.sigma_floor_crop_px
    effective=np.maximum(sigma,floor)
    if config.weighting=='uniform': effective=np.broadcast_to(floor,sigma.shape).copy()
    weights=np.ones_like(sigma)
    if config.weighting=='uncertainty_visibility':weights=np.maximum(visibility,config.visibility_floor)
    # Invalid observations must never enter a loss, even if their inputs are NaN.
    return np.where(valid,effective,1.),np.where(valid,weights,0.)


def robust_penalty(residual, scale, kind='geman_mcclure'):
    squared=residual.square()
    if kind=='geman_mcclure':return squared/(scale**2+squared)
    # Same small-residual curvature as the baseline, but Cauchy does not
    # saturate to a constant: large residuals retain stronger gradients.
    if kind=='cauchy':return torch.log1p(squared/scale**2)
    raise ValueError('Unknown robust loss')


def mean_pose_prior(pose, weight):
    """Isotropic Gaussian on MANO's 45 mean-relative axis-angle parameters.

    This is a weak rest-pose regularizer, not a learned pose distribution,
    joint-limit constraint, or guarantee of anatomically plausible poses.
    """
    return weight*pose.square().mean()


def fit_hand(model, vertex_ids, xy, sigma, visibility, valid, crop_sizes, intrinsics, extrinsics,
             config=None):
    config=config or FittingConfig()
    xy=np.asarray(xy,float);sigma=np.asarray(sigma,float);visibility=np.asarray(visibility,float)
    valid=np.asarray(valid,bool).copy()
    c,n=valid.shape
    if xy.shape!=(c,n,2) or sigma.shape!=(c,n) or visibility.shape!=(c,n) or len(vertex_ids)!=n:
        raise ValueError('Observation dimensions disagree')
    if np.asarray(intrinsics).shape!=(c,3,3) or np.asarray(extrinsics).shape!=(c,4,4):
        raise ValueError('Expected calibrated K [C,3,3], world2cam [C,4,4]')
    crop_sizes=np.asarray(crop_sizes,float)
    if crop_sizes.shape!=(c,) or not np.isfinite(crop_sizes).all() or (crop_sizes<=0).any():
        raise ValueError('Expected positive per-camera crop sizes')
    if not np.isfinite(intrinsics).all() or not np.isfinite(extrinsics).all():
        raise ValueError('Nonfinite camera calibration')
    valid &= np.isfinite(xy).all(-1)&np.isfinite(sigma)&(sigma>0)&np.isfinite(visibility)
    valid &= (visibility>=0)&(visibility<=1)
    effective,weights=prepare_weights(sigma,visibility,crop_sizes,valid,config)
    safe_xy=np.where(valid[...,None],xy,0.)
    tri,tri_valid,support=triangulate(safe_xy,effective,weights,valid,intrinsics,extrinsics,
        config.triangulation_threshold,config.triangulation_min_views,config.triangulation_min_angle_deg)
    device=model.v_template.device
    tensor=lambda x:torch.as_tensor(x,dtype=torch.float64,device=device)
    ids=torch.as_tensor(vertex_ids,dtype=torch.long,device=device)
    # Root-dominant skinning vertices define a deterministic wrist/palm subset.
    palm=(model.lbs_weights[ids].argmax(-1)==0).cpu().numpy()
    use=palm&tri_valid
    if use.sum()<config.minimum_palm_landmarks:
        return dict(status='failed_initialization',reason='Too few reliable triangulated palm landmarks',
                    triangulated_count=int(tri_valid.sum()),palm_count=int(use.sum()))
    orientation=torch.zeros(1,3,dtype=torch.float64,device=device,requires_grad=True)
    translation=torch.zeros_like(orientation,requires_grad=True)
    pose=torch.zeros(1,45,dtype=torch.float64,device=device,requires_grad=True)
    betas=torch.zeros(1,10,dtype=torch.float64,device=device,requires_grad=True)
    def forward():return model(global_orient=orientation,hand_pose=pose,betas=betas,transl=translation*config.translation_parameter_scale_m)
    with torch.no_grad(): initial=forward().vertices[0,ids].cpu().numpy()
    try: rotation,_=rigid_alignment(initial[use],tri[use])
    except ValueError as e:return dict(status='failed_initialization',reason=str(e))
    with torch.no_grad():
        orientation.copy_(tensor(Rotation.from_matrix(rotation).as_rotvec())[None])
        rotated=forward().vertices[0,ids].cpu().numpy()
        translation.copy_(tensor(tri[use].mean(0)-rotated[use].mean(0))[None]/config.translation_parameter_scale_m)
    K=tensor(intrinsics);E=tensor(extrinsics);target=tensor(safe_xy)
    sig=tensor(effective);w=tensor(weights);mask=torch.as_tensor(valid,device=device)
    select=torch.as_tensor(use,device=device);tri_target=tensor(tri[use])
    def projections(vertices):
        camera=torch.einsum('cij,nj->cni',E[:,:3,:3],vertices)+E[:,None,:3,3]
        pixels=torch.einsum('cij,cnj->cni',K,camera)
        return pixels[...,:2]/pixels[...,2:].clamp_min(1e-6),camera[...,2]
    def objective(stage):
        vertices=forward().vertices[0,ids]
        if stage==0:
            return ((vertices[select]-tri_target)/config.alignment_scale_m).square().mean()
        uv,z=projections(vertices)
        residual=(uv-target)/sig[...,None]
        data=(robust_penalty(residual,config.robust_scale,config.robust_kind)*w[...,None])[mask].mean()
        # Keep the optimization physically in front of valid observing cameras.
        depth=1e4*torch.relu(.001-z[mask]).square().mean()
        prior=config.shape_prior_weight*betas.square().mean() if stage==2 else 0.
        if config.pose_prior_weight:prior=prior+mean_pose_prior(pose,config.pose_prior_weight)
        return data+prior+depth
    history=[]
    for stage,steps in enumerate(config.stage_steps):
        params=[orientation,translation]+([pose] if stage>=1 else [])+([betas] if stage==2 else [])
        for parameter in (orientation,translation,pose,betas):
            parameter.requires_grad_(any(parameter is p for p in params))
            parameter.grad=None
        optimizer=torch.optim.LBFGS(params,lr=config.lbfgs_lr,max_iter=config.lbfgs_inner_steps,
            history_size=10,line_search_fn='strong_wolfe',tolerance_grad=config.tolerance_grad,
            tolerance_change=config.tolerance_change)
        previous=None;stable=0;calls=0
        def closure():
            nonlocal calls
            calls+=1;optimizer.zero_grad();loss=objective(stage)
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite fitting objective')
            loss.backward();return loss
        for step in range(steps):
            optimizer.step(closure)
            with torch.no_grad():value=float(objective(stage))
            if previous is not None and abs(previous-value)<=config.early_stop_relative*max(1.,abs(previous)):
                stable+=1
            else:stable=0
            previous=value
            if stable>=config.early_stop_patience:break
        history.append(dict(stage=stage+1,outer_steps=step+1,closure_evaluations=calls,loss=value,
                            stop_reason='loss_change' if stable>=config.early_stop_patience else 'iteration_cap'))
    with torch.no_grad():
        output=forward();vertices=output.vertices[0];uv,depth=projections(vertices[ids])
        error=torch.linalg.vector_norm(uv-target,dim=-1)
    front=bool((depth[mask]>0).all())
    return dict(status='ok' if front else 'failed_cheirality',config=asdict(config),stages=history,
        iteration_cap_reached=any(h['stop_reason']=='iteration_cap' for h in history),
        global_orient=orientation.detach().cpu().numpy()[0],hand_pose=pose.detach().cpu().numpy()[0],
        betas=betas.detach().cpu().numpy()[0],translation=translation.detach().cpu().numpy()[0]*config.translation_parameter_scale_m,
        vertices=vertices.cpu().numpy(),joints=output.joints[0].cpu().numpy(),
        projected_xy=uv.cpu().numpy(),triangulated=tri,triangulated_valid=tri_valid,
        triangulation_inliers=support,valid=valid,effective_sigma=effective,visibility_weight=weights,
        triangulated_count=int(tri_valid.sum()),palm_count=int(use.sum()),
        mean_reprojection_crop_px=float((error/tensor(crop_sizes)[:,None]*256)[mask].mean()),
        pose_mean_squared_deviation=float(pose.detach().square().mean()),
        shape_mean_squared_deviation=float(betas.detach().square().mean()),
        mean_reprojection_px=float(error[mask].mean()),median_reprojection_px=float(error[mask].median()))
