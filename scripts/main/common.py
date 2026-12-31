"""Entry point options and checkpoint provenance for SARL."""
import argparse
from pathlib import Path
import warnings

import torch

from datasets.protocol import INTERVAL, split_scenes
from models.framework.config import DEFAULT_CONFIG, load_config


def parse_args(training):
    parser = argparse.ArgumentParser(description="Train SARL" if training else "Evaluate SARL")
    parser.add_argument("--dataset", choices=tuple(INTERVAL), default="sloper4d")
    parser.add_argument("--data-root", type=Path, help="Dataset directory, default Extra/<dataset>")
    parser.add_argument("--cfg", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--state_dict", type=Path, required=not training,
                        help="SARL checkpoint. In training this initializes the weights only.")
    parser.add_argument("--batch-size", type=int, default=32)
    if training:
        parser.add_argument("--epochs", type=int, default=400)
        parser.add_argument("--output", type=Path, default=Path("save_state"))
    args = parser.parse_args()
    if args.batch_size <= 0 or (training and args.epochs <= 0):
        parser.error("Batch size and epoch count must be positive")
    if args.data_root is None:
        args.data_root = Path("Extra") / args.dataset
    return args


def check_checkpoint(state, dataset):
    if "dataset" not in state:
        warnings.warn("Legacy checkpoint: verify its training split before comparing results.")
        return
    if state["dataset"] != dataset:
        raise ValueError(f"Checkpoint trained on {state['dataset']}, requested {dataset}")
    if dataset == "sloper4d":
        scenes = state.get("train_scenes")
        if not scenes or set(scenes) != set(split_scenes(True)):
            raise ValueError(f"Unexpected SLOPER4D training scenes in checkpoint: {scenes}")


def build_model(args, device="cuda"):
    from models.framework.SarL import SarL

    model = SarL(load_config(args.cfg))
    if args.state_dict is not None:
        state = torch.load(args.state_dict, map_location="cpu")
        check_checkpoint(state, args.dataset)
        model.load_state_dict(state["net"])
    return model.to(device)
