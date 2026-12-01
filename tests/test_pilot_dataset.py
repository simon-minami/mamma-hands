import json,tempfile,unittest,tarfile
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from mamma_hands.dataset import PilotDataset
from mamma_hands.landmarks import MANO_FINGERTIP_FPS_128

class PilotDatasetTests(unittest.TestCase):
    def fixture(self,root,subject='s01'):
        im=np.zeros((256,256,3),np.uint8);im[:,0]=255
        Image.fromarray(im).save(root/'crop.png')
        xy=np.full((2,64,2),40,dtype=np.float32);xy[:,:,1]=80
        np.savez(root/'targets.npz',crop_xy=xy,visible=np.ones((2,64),bool),in_image=np.ones((2,64),bool))
        rows=[dict(sequence=subject+'/notebook_use_01',source_frame=80,camera=1,side=s,image='crop.png',object='notebook') for s in ['left','right']]
        manifest=dict(format='mamma_hands_pilot_v1',vertex_ids=list(MANO_FINGERTIP_FPS_128[:64]),split='train',targets='targets.npz',samples=rows)
        path=root/'manifest.json';path.write_text(json.dumps(manifest));return path

    def test_left_mirror_and_cache_equivalence(self):
        with tempfile.TemporaryDirectory() as d:
            p=self.fixture(Path(d));lazy=PilotDataset(p);cached=PilotDataset(p,cache_images=True)
            left,right=lazy[0],lazy[1]
            self.assertAlmostEqual(float(left['coordinates'][0,0]),2*215/256-1)
            self.assertAlmostEqual(float(right['coordinates'][0,0]),2*40/256-1)
            self.assertTrue(torch.equal(left['image'],right['image'].flip(-1)))
            for i in range(2):
                for k in ['image','coordinates','visibility','coordinate_valid']:
                    self.assertTrue(torch.equal(lazy[i][k],cached[i][k]))

    def test_training_rejects_validation_subject(self):
        with tempfile.TemporaryDirectory() as d:
            p=self.fixture(Path(d),'s05')
            with self.assertRaisesRegex(ValueError,'leakage'):PilotDataset(p)

    def test_archive_matches_loose_images_and_detects_missing_members(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);p=self.fixture(root);expected=PilotDataset(p,cache_images=True)
            with tarfile.open(root/'crops.tar','w') as archive:
                archive.add(root/'crop.png',arcname='crop.png')
            (root/'crop.png').unlink()
            for cached in [False,True]:
                actual=PilotDataset(p,cache_images=cached)
                for i in range(2):
                    for key in ['image','coordinates','visibility','coordinate_valid']:
                        self.assertTrue(torch.equal(expected[i][key],actual[i][key]))
            with tarfile.open(root/'crops.tar','w'):pass
            with self.assertRaisesRegex(ValueError,'missing'):PilotDataset(p,cache_images=True)

    def test_shard_offsets_partial_masks_and_new_subject(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);p=self.fixture(root,'s08');expected=PilotDataset(p,cache_images=True)
            with tarfile.open(root/'part.tar','w') as a:a.add(root/'crop.png',arcname='crop.png')
            with tarfile.open(root/'part.tar') as a:member=a.getmember('crop.png')
            import hashlib
            data=json.loads(p.read_text())
            for r in data['samples']:r.update(crop_archive='part.tar',image_offset=member.offset_data,image_bytes=member.size,sha256=hashlib.sha256((root/'crop.png').read_bytes()).hexdigest())
            p.write_text(json.dumps(data));(root/'crop.png').unlink()
            with np.load(root/'targets.npz') as a:targets={k:a[k].copy() for k in a.files}
            targets['in_image'][:,0]=False;np.savez(root/'targets.npz',**targets)
            for cached in [False,True]:
                actual=PilotDataset(p,cache_images=cached)
                for i in range(2):
                    self.assertTrue(torch.equal(expected[i]['image'],actual[i]['image']))
                    self.assertFalse(actual[i]['coordinate_valid'][0]);self.assertFalse(actual[i]['visibility_valid'][0]);self.assertTrue(actual[i]['coordinate_valid'][1:].all())
            data['samples'][0]['image_offset']+=1;p.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError,'checksum'):PilotDataset(p,cache_images=True)
