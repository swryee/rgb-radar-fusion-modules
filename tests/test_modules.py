"""Small, data-free checks for the extracted RGB/radar fusion modules.

Run with: python -m unittest discover -s tests -v
Requires PyTorch; no dataset, checkpoint, GPU or Ultralytics installation.
"""
import unittest

import torch

from fusion.consistency_group_gate import ConsistencyGroupGate
from fusion.reliable_spatial_align import ReliableSpatialAlign


class FusionModuleTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.base = torch.randn(2, 16, 12, 12)
        self.enhanced = torch.randn_like(self.base)
        self.rgb = torch.randn(2, 8, 12, 12)
        self.radar = torch.randn_like(self.rgb)

    def test_consistency_gate_initialization_and_ablation(self):
        for groups in (1, 4):
            for consistency in (False, True):
                with self.subTest(groups=groups, consistency=consistency):
                    module = ConsistencyGroupGate(16, 8, 8, groups=groups, consistency=consistency).eval()
                    result = module([self.base, self.enhanced, self.rgb, self.radar])
                    expected = self.base + 0.1 * (self.enhanced - self.base)
                    torch.testing.assert_close(result, expected, atol=1e-6, rtol=1e-6)

    def test_consistency_gate_gradients(self):
        module = ConsistencyGroupGate(16, 8, 8, groups=4)
        module([self.base, self.enhanced, self.rgb, self.radar]).square().mean().backward()
        for name in ('spatial_pred.weight', 'channel_fc2.weight', 'cons_pred.weight'):
            grad = dict(module.named_parameters())[name].grad
            self.assertIsNotNone(grad, name)
            self.assertTrue(torch.isfinite(grad).all(), name)
            self.assertGreater(grad.abs().sum().item(), 0, name)

    def test_alignment_identity_and_ablation(self):
        r2, i2 = self.radar, self.rgb
        r3 = torch.randn(2, 8, 6, 6)
        i3 = torch.randn_like(r3)
        for coarse in (False, True):
            for reliability in (False, True):
                with self.subTest(coarse=coarse, reliability=reliability):
                    module = ReliableSpatialAlign(8, 8, 8, 8, groups=4, coarse=coarse, reliability=reliability).eval()
                    torch.testing.assert_close(module([r2, i2, r3, i3]), r2, atol=1e-5, rtol=1e-5)

    def test_alignment_gradients(self):
        module = ReliableSpatialAlign(8, 8, 8, 8, groups=4).train()
        r3 = torch.randn(2, 8, 6, 6)
        module([self.radar, self.rgb, r3, torch.randn_like(r3)]).square().mean().backward()
        for name in ('fine_offset.weight', 'rel.weight', 'coarse_net.1.weight'):
            grad = dict(module.named_parameters())[name].grad
            self.assertIsNotNone(grad, name)
            self.assertTrue(torch.isfinite(grad).all(), name)


if __name__ == '__main__':
    unittest.main()
