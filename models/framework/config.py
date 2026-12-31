"""Configuration shared by the training and evaluation entry points."""
from pathlib import Path
from types import SimpleNamespace

import yaml

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "pose_15.yaml"


def load_config(path=DEFAULT_CONFIG):
    with open(path, encoding="utf-8") as stream:
        cfg = yaml.safe_load(stream)
    expected = {"NETWORK": {"pose_dim", "VOTE", "REFINE"},
                "LOSS": {"VOTE_LOSS", "PRIOR_LOSS"}}
    if not isinstance(cfg, dict) or set(cfg) != set(expected):
        raise ValueError("Expected NETWORK and LOSS sections")
    for section, keys in expected.items():
        values = cfg[section]
        if not isinstance(values, dict) or set(values) != keys:
            raise ValueError(f"Expected {section} fields {sorted(keys)}")
        for key in keys - {"pose_dim"}:
            if not isinstance(values[key], bool):
                raise ValueError(f"{section}.{key} must be a boolean")
    if type(cfg["NETWORK"]["pose_dim"]) is not int or cfg["NETWORK"]["pose_dim"] != 15:
        raise ValueError("The released datasets and pose prior use 15 joints")
    if cfg["LOSS"]["VOTE_LOSS"] and not cfg["NETWORK"]["VOTE"]:
        raise ValueError("VOTE_LOSS requires NETWORK.VOTE")
    return SimpleNamespace(**{k: SimpleNamespace(**v) for k, v in cfg.items()})
