import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from export_material_b_final import auxiliary_chroma, render


class MaterialBTests(unittest.TestCase):
    def test_line_detection_leaves_neutral_and_green(self):
        pixels=np.array([[[255,0,0,255],[180,60,230,255],[20,200,205,255],
                          [90,145,40,255],[184,181,172,255]]],dtype=np.uint8)
        self.assertEqual(auxiliary_chroma(pixels).tolist(),[[True,True,True,False,False]])

    def test_material_and_line_permissions_remain_disjoint(self):
        base=np.full((40,40,4),240,dtype=np.uint8)
        base[:,:,3]=255
        building=np.zeros((40,40),bool)
        building[5:35,5:35]=True
        refs=np.zeros_like(building)
        refs[32,8:20]=True
        base[refs,:3]=[242,30,32]
        road=np.zeros_like(building)
        road[:,22:25]=True
        plants=np.zeros_like(building)
        plants[11:18,11:18]=True
        result,masks,stats=render(base,base,[building],road,refs,plants,refs,building,building)
        self.assertFalse((masks["material_authorized"] & masks["auxiliary_line_authorized"]).any())
        self.assertTrue(np.array_equal(result[road|plants],base[road|plants]))
        self.assertTrue(np.array_equal(result[:,:,3],base[:,:,3]))
        self.assertEqual(stats["line_changed"],12)
        self.assertGreater(stats["material_changed"],0)
