"""Evaluate a fixed checkpoint on the held-out split."""
from pathlib import Path
import sys
import time

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from datasets.protocol import build_dataset
from scripts.eval_utils import setup_seed
from scripts.main.common import build_model, parse_args
from scripts.main.metrics import PoseMetrics


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    metrics = PoseMetrics(model.pose_dim)
    device = next(model.parameters()).device
    elapsed = 0.0
    for sample in tqdm(loader):
        points = sample["human_points_local"].to(device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        pose = model(points)["pose"]
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed += time.perf_counter() - start
        metrics.update(pose.cpu().numpy(), sample["smpl_joints_local"].cpu().numpy())
    result = metrics.compute()
    result["fps"] = metrics.count / elapsed
    return result


def main():
    args = parse_args(training=False)
    setup_seed(10)
    model = build_model(args)
    data = build_dataset(args.dataset, args.data_root, training=False)
    loader = DataLoader(data, batch_size=args.batch_size, shuffle=False)
    result = evaluate(model, loader)
    print(f"Samples: {len(data)} | Params: {sum(p.numel() for p in model.parameters()):,} | "
          f"Forward speed: {result['fps']:.2f} FPS")
    print(f"MPJPE: {result['mpjpe'] * 1000:.2f} mm | "
          f"PA-MPJPE: {result['pa_mpjpe'] * 1000:.2f} mm | "
          f"PCK@100mm: {result['pck']:.2%}")
    for index, (pck, error) in enumerate(zip(result["joint_pck"], result["joint_mpjpe"])):
        print(f"Joint {index + 1}: PCK@100mm {pck:.2%} | MPJPE {error * 1000:.2f} mm")


if __name__ == "__main__":
    main()
