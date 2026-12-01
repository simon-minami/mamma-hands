"""Numerical and gradient parity with the released MAMMA coordinate objective."""
import importlib.util
from pathlib import Path
import unittest
import torch
from mamma_hands.losses import MammaHandsLoss

class PilotLossTests(unittest.TestCase):
 def test_reference_values_and_gradients_including_capped_points(self):
  path=Path(__file__).resolve().parents[1]/'third_party/mamma/landmarks/lib/models/models_2d/loss.py'
  spec=importlib.util.spec_from_file_location('reference_loss',path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
  values=torch.tensor([[[.1,.2,-1.],[.9,-.8,-4.],[.3,.4,.2]]],requires_grad=True);other=values.detach().clone().requires_grad_(True);target=torch.zeros(1,3,2);logits=torch.tensor([[[.2],[-.3],[.7]]],requires_grad=True);other_logits=logits.detach().clone().requires_grad_(True);vis=torch.tensor([[[1.],[0.],[1.]]])
  ref=m.JointGNLLLoss({'joints2d':100.,'total':1.})({'joints2d':values},{'joints':target})['loss']+torch.nn.functional.binary_cross_entropy_with_logits(logits,vis)
  actual=MammaHandsLoss(100.,1.,25.)({'coordinates':other[...,:2],'log_sigma':other[...,2:],'visibility_logits':other_logits},target,vis)['loss']
  torch.testing.assert_close(actual,ref);ref.backward();actual.backward();torch.testing.assert_close(other.grad,values.grad);torch.testing.assert_close(other_logits.grad,logits.grad)
  self.assertEqual(float(other.grad[0,1,:2].abs().sum()),0.)
  self.assertGreater(float(other.grad[0,1,2]),0.) # Cap leaves the log-sigma term intact.
 def test_cap_does_not_clamp_entire_nll_and_legacy_is_unchanged(self):
  xy=torch.tensor([[[2.,0.]]]);target=torch.zeros_like(xy);logs=torch.tensor([[-2.]])
  capped,residual=MammaHandsLoss(100.,1.,25.).coordinate_terms(xy,target,logs)
  self.assertGreater(float(residual),25.)
  self.assertAlmostEqual(float(capped),21.)
  uncapped,_=MammaHandsLoss().coordinate_terms(xy,target,logs)
  self.assertAlmostEqual(float(uncapped),float(residual)-4,places=4)
