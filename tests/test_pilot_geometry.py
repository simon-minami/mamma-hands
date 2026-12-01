import importlib.util
from pathlib import Path
import sys
import unittest
import numpy as np

TOOLS=Path(__file__).resolve().parents[1]/'tools/data_audit'
sys.path.insert(0,str(TOOLS))
import support_filter as support
from fast_visibility import visibility

class PilotGeometryTests(unittest.TestCase):
    def test_ray_front_back_and_two_sided(self):
        points=np.array([[0.,0.,2.],[3.,0.,2.]])
        tri=np.array([[[-1.,-1.,1.],[1.,-1.,1.],[0.,1.,1.]]])
        np.testing.assert_array_equal(visibility(points,tri),[False,True])
        np.testing.assert_array_equal(visibility(points,tri[:,::-1]),[False,True])
        np.testing.assert_array_equal(visibility(points,tri*3),[True,True])
        # A surface only 0.5 mm ahead is within the existing tolerance.
        np.testing.assert_array_equal(visibility(points,tri*1.9995),[True,True])

    def test_frustum_detects_foreground_not_background(self):
        old=support.SUPPORT_ENVELOPES
        try:
            e=np.eye(4);k=np.eye(3);xy=np.array([[-.1,-.1],[.1,.1]])
            camera=np.array([[0.,0.,2.]])
            support.SUPPORT_ENVELOPES={'box':([-.05,-.05,.8],[.05,.05,1.2])}
            self.assertEqual(support.exclusion_frustum(xy,camera,e,k,margin=0),'box')
            support.SUPPORT_ENVELOPES={'box':([-.05,-.05,3.],[.05,.05,4.])}
            self.assertIsNone(support.exclusion_frustum(xy,camera,e,k,margin=0))
            support.SUPPORT_ENVELOPES={'box':([1.,1.,.8],[2.,2.,1.2])}
            self.assertIsNone(support.exclusion_frustum(xy,camera,e,k,margin=0))
        finally:support.SUPPORT_ENVELOPES=old

    def test_fast_matches_reference_random_geometry(self):
        spec=importlib.util.spec_from_file_location('pilot_visibility_ref',TOOLS.parent/'arctic_viewer/prepare.py')
        ref=importlib.util.module_from_spec(spec);spec.loader.exec_module(ref)
        rng=np.random.default_rng(813)
        for _ in range(5):
            p=rng.normal(size=(64,3));p[:,2]+=4
            t=rng.normal(size=(500,3,3));t[:,:,2]+=3
            np.testing.assert_array_equal(visibility(p,t),ref.visibility(p,t))
