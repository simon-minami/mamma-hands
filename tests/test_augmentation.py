import unittest
import torch
from mamma_hands.augmentation import affine_batch,augment_batch
from mamma_hands.transforms import normalize_images,pixels_to_normalized,normalized_to_pixels

class AugmentationTests(unittest.TestCase):
 def batch(self):
  rgb=torch.zeros(1,3,256,256);rgb[:,:,70,40]=1
  return dict(image=normalize_images(rgb),coordinates=pixels_to_normalized(torch.tensor([[[40.,70.],[254.,254.]]])),visibility=torch.tensor([[[1.],[0.]]]),coordinate_valid=torch.ones(1,2,dtype=torch.bool),visibility_valid=torch.ones(1,2,dtype=torch.bool))
 def test_translation_moves_image_and_landmark_together_and_masks_border(self):
  b=self.batch();r=affine_batch(b,torch.eye(2)[None],torch.tensor([[10/128,5/128]]));torch.testing.assert_close(normalized_to_pixels(r['coordinates'])[0,0],torch.tensor([50.,75.]))
  flat=r['image'][0,0].argmax().item();self.assertEqual(divmod(flat,256),(75,50));self.assertEqual(r['coordinate_valid'].tolist(),[[True,False]]);torch.testing.assert_close(r['visibility'],b['visibility'])
 def test_rotation_pixel_center_convention(self):
  b=self.batch();r=affine_batch(b,torch.tensor([[[0.,-1.],[1.,0.]]]),torch.zeros(1,2));torch.testing.assert_close(normalized_to_pixels(r['coordinates'])[0,0],torch.tensor([185.,40.]))
  self.assertEqual(divmod(r['image'][0,0].argmax().item(),256),(40,185))
 def test_seed_is_independent_of_global_rng_and_does_not_mutate_batch(self):
  b=self.batch();before=b['coordinates'].clone();a=augment_batch(b,42);torch.rand(20);c=augment_batch(b,42)
  torch.testing.assert_close(a['image'],c['image']);torch.testing.assert_close(a['coordinates'],c['coordinates']);torch.testing.assert_close(b['coordinates'],before)
  self.assertTrue(torch.isfinite(a['image']).all());self.assertTrue(torch.isfinite(a['coordinates']).all())
