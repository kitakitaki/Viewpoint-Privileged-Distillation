"""Metric definitions and local-shape diagnostics, independent of model weights."""

import unittest

import numpy as np
import torch

from revision.depth_metrics import measure
from revision.evaluate import metrics as legacy


class DepthMetricsTest(unittest.TestCase):
    def test_legacy_and_official_definitions(self):
        from third_party.depth_anything_v2.metric_depth.util.metric import eval_depth
        truth = np.array([2., 5., 10., 20., 40.])
        pred = np.array([2.2, 3., 11., 25., 35.])
        result = measure(pred, truth)
        for key,value in legacy(pred, truth).items():
            self.assertEqual(result[key],value)
        official = eval_depth(torch.tensor(pred),torch.tensor(truth))
        for key,name in (("abs_rel","abs_rel"),("sq_rel","sq_rel"),("rmse_m","rmse"),
                         ("rmse_log","rmse_log"),("delta1","d1"),("delta2","d2"),("delta3","d3")):
            self.assertAlmostEqual(result[key],official[name],places=7)

    def test_shape_and_distance_are_distinct(self):
        truth = [19.,20.,21.]
        flat = measure([20.,20.,20.],truth)
        shifted = measure([21.,22.,23.],truth)
        self.assertAlmostEqual(flat["shape_mae_m"],2/3)
        self.assertEqual(flat["mean_depth_mae_m"],0.)
        self.assertEqual(shifted["shape_mae_m"],0.)
        self.assertEqual(shifted["mean_depth_mae_m"],2.)
        self.assertLess(flat["abs_rel"],shifted["abs_rel"])

    def test_threshold_is_strict(self):
        result = measure([8.,10.,12.5],[10.,10.,10.])
        self.assertEqual(result["delta1"],1/3)
        self.assertEqual(result["delta2"],1.)


if __name__ == "__main__":
    unittest.main()
