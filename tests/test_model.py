import importlib.util
import math
from pathlib import Path
import sys
import types
import unittest

import torch

from mamma_hands import MammaHandsConfig, MammaHandsNet, MammaHandsLoss
from mamma_hands.checkpoint import load_vitpose_backbone, resize_position_embeddings
from mamma_hands.transforms import pixels_to_normalized, normalized_to_pixels, normalized_sigma_to_pixels

ROOT = Path(__file__).resolve().parents[1]


def tiny(**kwargs):
    return MammaHandsNet(MammaHandsConfig(embed_dim=32, encoder_depth=2, encoder_heads=4,
                                        decoder_layers=2, decoder_heads=4, feedforward_dim=64,
                                        **kwargs), allow_random_init=True)


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_requires_explicit_initialization(self):
        with self.assertRaisesRegex(ValueError, 'vitpose_checkpoint'):
            MammaHandsNet()

    def test_shapes_and_frozen_encoder_backward(self):
        model = tiny().train()
        self.assertFalse(model.backbone.training)
        self.assertTrue(model.decoder.training)
        x = torch.randn(2, 3, 256, 256)
        with torch.no_grad():
            torch.testing.assert_close(model.backbone(x), model.backbone(x), rtol=0, atol=0)
        out = model(x)
        self.assertEqual(out['coordinates'].shape, (2, 64, 2))
        for key in ('log_sigma', 'sigma', 'visibility_logits', 'visibility'):
            self.assertEqual(out[key].shape, (2, 64, 1))
            self.assertTrue(torch.isfinite(out[key]).all())
        self.assertTrue((out['sigma'] > 0).all())
        losses = MammaHandsLoss()(out, torch.rand(2,64,2)*2-1, torch.zeros(2,64,1))
        losses['loss'].backward()
        self.assertTrue(all(p.grad is None and not p.requires_grad for p in model.backbone.parameters()))
        for module in (model.decoder.query_embed, model.decoder.landmarks, model.decoder.vis_prob):
            self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for p in module.parameters()))
        model.eval().train()
        self.assertFalse(model.backbone.training)

    def test_optional_unfreeze_respects_no_grad(self):
        model = tiny()
        model.set_encoder_frozen(False)
        model.train()
        self.assertTrue(model.backbone.training)
        self.assertTrue(all(p.requires_grad for p in model.backbone.parameters()))
        x = torch.randn(1,3,256,256)
        with torch.no_grad():
            self.assertFalse(model(x)['coordinates'].requires_grad)
        out = model(x)
        out['coordinates'].sum().backward()
        self.assertIsNotNone(model.backbone.patch_embed.proj.weight.grad)
        model.set_encoder_frozen(True)
        self.assertFalse(model.backbone.training)

    def test_reference_decoder_parity(self):
        # Import only the upstream lightweight decoder, not its Lightning app.
        directory = ROOT/'third_party/mamma/landmarks/lib/models/models_2d'
        package = types.ModuleType('_mamma_test_reference')
        package.__path__ = [str(directory)]
        sys.modules[package.__name__] = package
        spec = importlib.util.spec_from_file_location(package.__name__+'.mvhead', directory/'mvhead.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        reference = module.MammaNetDecoder(d_model=32, n_heads=4, n_layers=2, n_landmarks=64,
                                           transformer_dim_feedforward=64, dropout=.1,
                                           visibility=True, contact=False, floor_contact=False).eval()
        ours = tiny().decoder.eval()
        ours.load_state_dict(reference.state_dict(), strict=True)
        features, pos = torch.randn(2,32,16,16), torch.randn(1,257,32)
        with torch.no_grad():
            expected, actual = reference(features,pos), ours(features,pos)
        torch.testing.assert_close(torch.cat((actual['coordinates'],actual['log_sigma']),-1), expected['joints2d'])
        torch.testing.assert_close(actual['visibility_logits'], expected['visibility'])

    def test_checkpoint_loading_and_position_interpolation(self):
        model = tiny()
        state = {f'module.backbone.{k}': v.clone() for k,v in model.backbone.state_dict().items()}
        old_pos = torch.randn(1,193,32)
        state['module.backbone.pos_embed'] = old_pos
        state['module.keypoint_head.unused'] = torch.zeros(1)
        load_vitpose_backbone(model.backbone, {'state_dict':state})
        self.assertEqual(model.backbone.pos_embed.shape, (1,257,32))
        torch.testing.assert_close(model.backbone.pos_embed[:,:1], old_pos[:,:1])
        torch.testing.assert_close(model.backbone.patch_embed.proj.weight, state['module.backbone.patch_embed.proj.weight'])
        del state['module.backbone.blocks.0.norm1.weight']
        with self.assertRaisesRegex(ValueError,'missing='):
            load_vitpose_backbone(model.backbone, {'state_dict':state})
        with self.assertRaisesRegex(ValueError,'source grid'):
            resize_position_embeddings(old_pos, (12,12), (16,16))
        # Even equal token counts must interpolate when grid aspect ratio changes.
        a = resize_position_embeddings(old_pos, (16,12), (12,16))
        self.assertFalse(torch.equal(a[:,1:], old_pos[:,1:]))

    def test_fixed_vertex_order_and_checkpoint_roundtrip(self):
        model = tiny(num_landmarks=128).eval()
        other = tiny(num_landmarks=128).eval()
        other.load_state_dict(model.state_dict(), strict=True)
        self.assertEqual(model.landmark_vertex_ids[:5].tolist(), [744,320,443,554,671])
        self.assertEqual(len(set(model.landmark_vertex_ids.tolist())),128)
        with torch.no_grad():
            x=torch.randn(1,3,256,256)
            a,b=model(x),other(x)
        self.assertEqual(a['coordinates'].shape, (1,128,2))
        torch.testing.assert_close(a['coordinates'],b['coordinates'])
        with self.assertRaisesRegex(ValueError,'Expected RGB'):
            model(torch.zeros(1,3,256,192))

    def test_coordinate_helpers(self):
        pixels=torch.tensor([[0.,0.],[128.,64.],[256.,256.],[-5.,300.]])
        norm=pixels_to_normalized(pixels)
        torch.testing.assert_close(norm[:3],torch.tensor([[-1.,-1.],[0.,-.5],[1.,1.]]))
        torch.testing.assert_close(normalized_to_pixels(norm),pixels)
        self.assertEqual(normalized_sigma_to_pixels(torch.tensor(.1)).item(), torch.tensor(12.8).item())

    def test_loss_masks_occluded_coordinates_and_empty_targets(self):
        xy=torch.zeros(1,2,2,requires_grad=True)
        logs=torch.zeros(1,2,1,requires_grad=True)
        logits=torch.zeros(1,2,1,requires_grad=True)
        output=dict(coordinates=xy,log_sigma=logs,visibility_logits=logits)
        target=torch.tensor([[[1.,2.],[float('nan'),float('nan')]]])
        labels=torch.tensor([[[0.],[float('nan')]]])
        mask=torch.tensor([[True,False]])
        losses=MammaHandsLoss()(output,target,labels,coordinate_valid=mask,visibility_valid=mask)
        self.assertAlmostEqual(losses['coordinate_nll'].item(),2.5)
        self.assertAlmostEqual(losses['visibility_bce'].item(),math.log(2),places=6)
        losses['loss'].backward()
        self.assertTrue(torch.isfinite(xy.grad).all())
        self.assertGreater(xy.grad[0,0].abs().sum(),0) # Occluded still gets coordinate supervision.
        self.assertEqual(xy.grad[0,1].abs().sum(),0)
        empty=torch.zeros_like(mask)
        losses=MammaHandsLoss()(output,target,labels,coordinate_valid=empty,visibility_valid=empty)
        self.assertEqual(losses['loss'].item(),0)
        losses['loss'].backward()


if __name__=='__main__': unittest.main()
