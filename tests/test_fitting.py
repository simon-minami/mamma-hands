import unittest
import numpy as np
import torch
from mamma_hands.fitting_geometry import undo_crop,project,triangulate,rigid_alignment
from mamma_hands.fitting import FittingConfig,prepare_weights,robust_penalty,mean_pose_prior


class FittingTests(unittest.TestCase):
    def test_optional_prior_and_matched_robust_curvature(self):
        pose=torch.tensor([[-.4,.2,0.]],dtype=torch.float64,requires_grad=True)
        mean_pose_prior(pose,.01).backward()
        self.assertTrue(torch.all(pose.detach()*pose.grad>=0))
        self.assertEqual(float(mean_pose_prior(pose,0)),0.)
        r=torch.tensor([1e-5,1.,1000.],dtype=torch.float64,requires_grad=True)
        base=robust_penalty(r,8.)
        alt=robust_penalty(r,8.,'cauchy')
        torch.testing.assert_close(base[0],alt[0],rtol=1e-10,atol=1e-20)
        alt.sum().backward();self.assertTrue(torch.isfinite(r.grad).all())
        self.assertGreater(float(alt[-1]),float(base[-1]))
        with self.assertRaises(ValueError):FittingConfig(pose_prior_weight=-1)
        with self.assertRaises(ValueError):FittingConfig(robust_kind='unknown')

    def test_crop_flip_and_sigma_units(self):
        box=[100,200,512,512]
        original=np.array([[20.,60.],[100.,180.]])
        canonical=original.copy();canonical[:,0]=255-canonical[:,0]
        xy,sigma,valid=undo_crop(canonical/128-1,np.log(np.full((2,1),2/128)),box,'left')
        np.testing.assert_allclose(xy,original*2+[100,200]);np.testing.assert_allclose(sigma,4.)
        self.assertTrue(valid.all())
        _,_,bad=undo_crop(np.array([[np.nan,0.],[3.,0.]]),np.zeros((2,1)),box,'right')
        self.assertFalse(bad.any())

    def test_floors_and_invalid_observations(self):
        sigma=np.array([[.01,10.,np.nan],[.01,10.,1.]])
        v=np.array([[0.,.8,np.nan],[.1,1.,0.]])
        valid=np.array([[True,True,False],[True,True,False]])
        s,w=prepare_weights(sigma,v,[256,512],valid,FittingConfig())
        np.testing.assert_allclose(s,[[1,10,1],[2,10,1]])
        np.testing.assert_allclose(w,[[.2,.8,0],[.2,1,0]])
        a,b=prepare_weights(sigma,v,[256,512],valid,FittingConfig(weighting='uniform'))
        np.testing.assert_allclose(a,[[1,1,1],[2,2,1]])
        np.testing.assert_array_equal(b,valid.astype(float))
        r=torch.tensor([0.,1.,1000.],requires_grad=True)
        loss=robust_penalty(r,8.);loss.sum().backward()
        self.assertTrue(torch.isfinite(r.grad).all());self.assertLess(float(loss[-1]),1.)

    def test_triangulation_outlier_rejection_and_insufficient_views(self):
        K=np.tile(np.array([[800.,0,320],[0,800,240],[0,0,1]]),(5,1,1))
        E=np.tile(np.eye(4),(5,1,1));E[:,0,3]=np.linspace(-.4,.4,5)
        points=np.array([[.03,.1,2.],[.1,-.1,2.3]])
        xy,_=project(points,K,E);xy[0,0]+=150
        valid=np.ones((5,2),bool);valid[2:,1]=False
        tri,ok,support=triangulate(xy,np.ones((5,2)),np.ones((5,2)),valid,K,E)
        self.assertTrue(ok[0]);self.assertFalse(ok[1]);self.assertFalse(support[0,0])
        np.testing.assert_allclose(tri[0],points[0],atol=1e-8)
        E[:]=np.eye(4);xy,_=project(points,K,E)
        _,ok,_=triangulate(xy,np.ones((5,2)),np.ones((5,2)),np.ones((5,2),bool),K,E)
        self.assertFalse(ok.any())

    def test_rigid_alignment_no_reflection_or_scale(self):
        a=np.array([[0.,0,0],[1,0,0],[0,1,0],[0,0,1]])
        r=np.array([[0.,-1,0],[1,0,0],[0,0,1]]);b=a@r.T+[1,2,3]
        got,t=rigid_alignment(a,b)
        np.testing.assert_allclose(a@got.T+t,b,atol=1e-12)
        self.assertAlmostEqual(np.linalg.det(got),1.)
        with self.assertRaises(ValueError):rigid_alignment(np.zeros((3,3)),np.zeros((3,3)))

if __name__=='__main__':unittest.main()
