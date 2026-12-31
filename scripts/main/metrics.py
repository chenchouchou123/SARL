"""Joint errors in metres, accumulated per sample, including partial batches."""
import numpy as np

from scripts.eval_utils import reconstruction_error


class PoseMetrics:
    def __init__(self, joints=15):
        self.errors = np.zeros(joints, dtype=np.float64)
        self.hits = np.zeros(joints, dtype=np.int64)
        self.aligned_error = 0.0
        self.count = 0

    def update(self, pose, target):
        pose, target = np.asarray(pose, dtype=np.float64), np.asarray(target, dtype=np.float64)
        if (pose.shape != target.shape or pose.ndim != 3
                or pose.shape[1:] != (len(self.errors), 3)):
            raise ValueError("Expected matching [batch, joints, 3] poses")
        if not (np.isfinite(pose).all() and np.isfinite(target).all()):
            raise ValueError("Non-finite joint coordinate")
        distances = np.linalg.norm(pose - target, axis=-1)
        aligned = reconstruction_error(pose, target, reduction=None)
        if not np.isfinite(aligned).all():
            raise ValueError("Non-finite PA-MPJPE")
        self.errors += distances.sum(axis=0)
        self.hits += (distances < 0.1).sum(axis=0)
        self.aligned_error += aligned.sum()
        self.count += len(pose)

    def compute(self):
        if not self.count:
            raise ValueError("Empty evaluation set")
        return {"mpjpe": self.errors.mean() / self.count,
                "pa_mpjpe": self.aligned_error / self.count,
                "pck": self.hits.mean() / self.count,
                "joint_mpjpe": self.errors / self.count,
                "joint_pck": self.hits / self.count}
