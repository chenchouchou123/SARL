"""Regression checks without real training data, checkpoints or a GPU."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from datasets.protocol import check_scenes, split_scenes
from models.framework.config import DEFAULT_CONFIG, load_config
from models.framework.SarL import SarL
from scripts.main.common import check_checkpoint
from scripts.main.metrics import PoseMetrics


class ProtocolTests(unittest.TestCase):
    def test_split_and_stale_cache(self):
        train, test = split_scenes(True), split_scenes(False)
        self.assertEqual(test, ("seq009_running_002",))
        self.assertIn("seq007_garden_001", train)
        self.assertFalse(set(train).intersection(test))
        self.assertEqual(check_scenes([{"scene_name": test[0]}], test, "test.pkl"), list(test))
        with self.assertRaises(ValueError):
            check_scenes([{"scene_name": "seq007_garden_001"}], test, "test.pkl")
        with patch("datasets.protocol.SLOPER_TEST", train):
            with self.assertRaises(ValueError):
                split_scenes(False)

    def test_repeatable_single_point_crop(self):
        from datasets.LiDAR_dataset import lidar_Dataset
        data = lidar_Dataset.__new__(lidar_Dataset)
        data.is_train = data.augmentation = data.load_v2v = False
        data.fix_pts_num = data.return_torch = True
        data.interval, data.point_num = 1, 1024
        data.JOINTS_IDX = list(range(15))
        data.joint_24_regressor = torch.eye(24)
        data.default_trans = torch.zeros(3)
        data.valid_hkps = [{
            "smpl_verts": np.zeros((24, 3)), "smpl_joints": np.zeros((15, 3)),
            "mesh_dict": {"global_orient": np.zeros(3), "body_pose": np.zeros(69),
                          "betas": np.zeros(10)},
            "human_points": np.ones((1, 3)), "pc_dist": np.zeros((1, 15))}]
        self.assertEqual(tuple(data[0]["human_points_local"].shape), (1024, 3))
        data.valid_hkps[0]["human_points"] = np.arange(3 * 1500).reshape(1500, 3).astype(float)
        data.valid_hkps[0]["pc_dist"] = np.zeros((1500, 15))
        first = data[0]["human_points_local"]
        np.random.rand(100)
        torch.testing.assert_close(first, data[0]["human_points_local"])

    def test_provenance(self):
        state = {"dataset": "sloper4d", "train_scenes": split_scenes(True)}
        check_checkpoint(state, "sloper4d")
        with self.assertRaises(ValueError):
            check_checkpoint(state, "humanm3")
        state["train_scenes"] = split_scenes(False)
        with self.assertRaises(ValueError):
            check_checkpoint(state, "sloper4d")
        with self.assertWarns(UserWarning):
            check_checkpoint({"net": {}}, "sloper4d")


class MetricTests(unittest.TestCase):
    def test_partial_batch_and_order(self):
        target = np.random.RandomState(1).normal(size=(33, 15, 3))
        pred = target.copy()
        pred[:, :, 0] += 0.05
        pred[-1, :, 0] += 0.10
        for order in (np.arange(33), np.arange(33)[::-1]):
            metrics = PoseMetrics()
            for indices in (order[:32], order[32:]):
                metrics.update(pred[indices], target[indices])
            result = metrics.compute()
            self.assertAlmostEqual(result["mpjpe"], (32 * .05 + .15) / 33)
            self.assertAlmostEqual(result["pck"], 32 / 33)
            self.assertAlmostEqual(result["pa_mpjpe"], 0.0)

    def test_threshold_and_bad_predictions(self):
        target = np.zeros((1, 15, 3))
        pred = target.copy()
        pred[:, :, 0] = .1
        metrics = PoseMetrics()
        with self.assertRaises(ValueError):
            metrics.compute()
        metrics.update(pred, target)
        self.assertEqual(metrics.compute()["pck"], 0)
        pred[0, 0, 1] = np.nan
        with self.assertRaises(ValueError):
            metrics.update(pred, target)


class ModelTests(unittest.TestCase):
    def test_train_reload_and_evaluate(self):
        from scripts.main.common import build_model
        from scripts.main.train import train_epoch
        from scripts.main.test import evaluate

        torch.manual_seed(5)
        args = SimpleNamespace(dataset="sloper4d", cfg=DEFAULT_CONFIG, state_dict=None)
        model = build_model(args, device="cpu")
        batch = {"human_points_local": torch.rand(2, 1024, 3) * 2 - 1,
                 "smpl_joints_local": torch.rand(2, 15, 3),
                 "seg_label": torch.randint(0, 16, (2, 1024))}
        optimizer = torch.optim.Adam(model.parameters(), lr=5e-4)
        self.assertTrue(np.isfinite(train_epoch(model, [batch], optimizer, 1)))
        with TemporaryDirectory() as tmp:
            args.state_dict = Path(tmp) / "synthetic.pth"
            torch.save({"net": model.state_dict(), "dataset": args.dataset,
                        "train_scenes": list(split_scenes(True))}, args.state_dict)
            restored = build_model(args, device="cpu")
        result = evaluate(restored, [batch])
        with torch.no_grad():
            pose = model.eval()(batch["human_points_local"])["pose"]
        reference = (pose - batch["smpl_joints_local"]).norm(dim=-1).mean().item()
        self.assertAlmostEqual(reference, result["mpjpe"], places=5)
        self.assertTrue(np.isfinite(result["pa_mpjpe"]))

    def test_config_and_backward(self):
        torch.manual_seed(10)
        model = SarL()
        self.assertEqual(model.pose_dim, 15)
        self.assertTrue(load_config().NETWORK.REFINE)
        sample = {"human_points_local": torch.rand(1, 1024, 3) * 2 - 1,
                  "smpl_joints_local": torch.rand(1, 15, 3),
                  "seg_label": torch.randint(0, 16, (1, 1024))}
        out = model(sample["human_points_local"])
        self.assertEqual(tuple(out["pose"].shape), (1, 15, 3))
        for key in ("pose", "pose_r", "class_sum"):
            self.assertTrue(torch.isfinite(out[key]).all(), key)
        losses = model.all_loss(out, sample)
        self.assertEqual(losses["loss_prior"].item(), 0.0)
        self.assertTrue(torch.isfinite(losses["loss"]))
        losses["loss"].backward()
        for module in (model.gga, model.encoder, model.feature_fusion):
            grads = [p.grad for p in module.parameters() if p.grad is not None]
            self.assertTrue(grads and all(torch.isfinite(g).all() for g in grads))
        with torch.no_grad():
            model.cfg.LOSS.PRIOR_LOSS = True
            with_prior = model.all_loss(out, sample)
            torch.testing.assert_close(with_prior["loss"], losses["loss"] + with_prior["loss_prior"])


if __name__ == "__main__":
    unittest.main()
