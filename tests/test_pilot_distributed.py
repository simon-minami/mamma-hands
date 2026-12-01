"""Check exact global masking semantics for partitioned pilot batches."""
import torch
import unittest
from unittest.mock import patch
import importlib.util
from pathlib import Path
spec=importlib.util.spec_from_file_location('pilot',Path(__file__).resolve().parents[1]/'tools/train_pilot.py')
pilot=importlib.util.module_from_spec(spec);spec.loader.exec_module(pilot)
from mamma_hands import MammaHandsLoss

class DistributedLossTests(unittest.TestCase):
 def test_partitioned_masked_gradients_match_global(self):
     torch.manual_seed(4)
     model=torch.nn.Linear(3,4)
     class Net(torch.nn.Module):
         def forward(self,x):
             y=model(x)
             return dict(coordinates=y[...,:2],log_sigma=y[...,2:3],visibility_logits=y[...,3:4])
     net=Net(); criterion=MammaHandsLoss(100,1,25)
     b=dict(image=torch.randn(7,5,3),coordinates=torch.randn(7,5,2),visibility=torch.rand(7,5,1).round(),coordinate_valid=torch.rand(7,5)>.4,visibility_valid=torch.rand(7,5)>.7)
     b['visibility_valid'][:4]=False
     def forward(m,c,b):
         pred=m(b['image'])
         return pred,c(pred,b['coordinates'],b['visibility'],coordinate_valid=b['coordinate_valid'],visibility_valid=b['visibility_valid'])
     patcher=patch.object(pilot,'losses',forward);patcher.start();self.addCleanup(patcher.stop)
     _,full=forward(net,criterion,b);full['loss'].backward();expected=[p.grad.clone() for p in model.parameters()];model.zero_grad()
     total=0
     for rank in range(2):
         _,loss=pilot.distributed_batch_loss(net,criterion,b,rank,2)
         (loss['loss']/2).backward();total+=loss['loss'].detach()/2
     torch.testing.assert_close(total,full['loss'])
     for p,g in zip(model.parameters(),expected):torch.testing.assert_close(p.grad,g)

if __name__=="__main__":unittest.main()
