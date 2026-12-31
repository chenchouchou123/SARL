"""Train for a fixed number of epochs without consulting the held-out split."""
from datetime import datetime
from pathlib import Path
import sys

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from datasets.protocol import build_dataset, split_scenes
from scripts.eval_utils import setup_seed
from scripts.main.common import build_model, parse_args


def train_epoch(model, loader, optimizer, epoch):
    model.train()
    device = next(model.parameters()).device
    total = 0.0
    count = 0
    for step, sample in enumerate(loader):
        batch = {key: sample[key].to(device) for key in
                 ("human_points_local", "smpl_joints_local", "seg_label")}
        optimizer.zero_grad()
        predictions = model(batch["human_points_local"])
        losses = model.all_loss(predictions, batch)
        loss = losses["loss"]
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite loss at epoch {epoch}, batch {step}")
        loss.backward()
        optimizer.step()
        size = len(batch["human_points_local"])
        count += size
        total += loss.item() * size
        if step % 100 == 0:
            details = " ".join(f"{k}={v.item():.4f}" for k, v in losses.items())
            print(f"Epoch {epoch} [{step}/{len(loader)}] {details}")
    return total / count


def main():
    args = parse_args(training=True)
    setup_seed(10)
    model = build_model(args)
    data = build_dataset(args.dataset, args.data_root, training=True)
    loader = DataLoader(data, batch_size=args.batch_size, shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-4, betas=(0.9, 0.999))
    run = (args.output / args.dataset / "pose" / args.cfg.stem
           / datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
    run.mkdir(parents=True, exist_ok=False)
    metadata = {"dataset": args.dataset, "interval": data.interval,
                "training_samples": len(data), "seed": 10,
                "config": {k: vars(v) for k, v in vars(model.cfg).items()}}
    if args.dataset == "sloper4d":
        metadata["train_scenes"] = [s["scene_name"] for s in data.scene_data_list]
        metadata["test_scenes"] = list(split_scenes(False))
    print("Run:", run, metadata)
    for epoch in range(1, args.epochs + 1):
        loss = train_epoch(model, loader, optimizer, epoch)
        state = dict(metadata, net=model.state_dict(), optimizer=optimizer.state_dict(),
                     epoch=epoch)
        path = run / f"epoch{epoch:04d}.pth"
        torch.save(state, path)
        print(f"Epoch {epoch} mean loss {loss:.5f} saved to {path}")


if __name__ == "__main__":
    main()
