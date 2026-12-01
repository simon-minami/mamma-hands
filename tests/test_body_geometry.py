import unittest
import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location(
    'body_geometry', Path(__file__).resolve().parents[1] / 'tools/data_audit/body_geometry.py')
body_geometry = importlib.util.module_from_spec(spec)
spec.loader.exec_module(body_geometry)
non_hand_faces = body_geometry.non_hand_faces


class BodyFacesTest(unittest.TestCase):
    def test_removes_both_hands_and_wrist_seam(self):
        mapping = {'left_hand': list(range(778)),
                   'right_hand': list(range(778, 1556))}
        faces = np.array([[0, 1, 2], [778, 779, 780],
                          [777, 1556, 1557], [1555, 1557, 1558],
                          [1556, 1557, 1558]])
        np.testing.assert_array_equal(non_hand_faces(faces, mapping), faces[-1:])

    def test_rejects_overlapping_mapping(self):
        mapping = {'left_hand': list(range(778)), 'right_hand': list(range(778))}
        with self.assertRaises(ValueError):
            non_hand_faces(np.array([[0, 1, 2]]), mapping)


if __name__ == '__main__':
    unittest.main()
