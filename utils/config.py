import argparse
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import yaml


@dataclass
class DataConfig:
    batch_size: int = 8
    data_length: int = 2048
    sampling_frequency: int = 64000
    max_samples_per_class: int = 1000
    use_angular_resample: bool = False
    unified_Os: float = 0.0
    modalities: List[str] = field(default_factory=list)
    num_modalities: int = 0
    sample_num_each_signal: int = 10
    train: Any = None
    test: Any = None
    window_step: Optional[int] = None


@dataclass
class ModelConfig:
    name: str
    kwargs: Dict[str, Any] = field(default_factory=dict)
    ckpt_path: Optional[str] = None


@dataclass
class TrainConfig:
    num_epochs: int
    lr: float
    weight_decay: float
    seed: int
    device: str
    num_workers: int = 4
    use_causal_loss: bool = False
    lambda_recon: float = 0.0
    lambda_contrastive: float = 0.0
    contrast_on: str = "cls"
    lambdas: Dict[str, float] = field(default_factory=dict)


@dataclass
class Config:
    data: DataConfig
    model: ModelConfig
    train: TrainConfig


def parse_args():
    parser = argparse.ArgumentParser(description="Train model with YAML config")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/example.yaml",
        help="Config file path",
    )
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        help="Override config values, e.g. train.lr=1e-4 (can be used multiple times)",
    )
    parser.add_argument(
        "--name",
        type=str,
        default="run",
        help="Output directory name for logs and checkpoints",
    )
    return parser.parse_args()


def parse_override_value(raw: str):
    try:
        value = yaml.safe_load(raw)
    except Exception:
        return raw
    return raw if value is None else value


def iter_path_tokens(path: str):
    parts = [p for p in path.split(".") if p]
    for part in parts:
        m = re.match(r"([^\[]+)", part)
        if not m:
            continue
        name = m.group(1)
        yield ("key", name)
        rest = part[len(name) :]
        while rest:
            m = re.match(r"\[(\d+)\]", rest)
            if not m:
                break
            yield ("index", int(m.group(1)))
            rest = rest[m.end() :]


def set_by_path(cfg_dict: Dict[str, Any], path: str, value: Any) -> None:
    tokens = list(iter_path_tokens(path))
    cur: Any = cfg_dict
    for i, (kind, tok) in enumerate(tokens):
        last = i == len(tokens) - 1
        if kind == "key":
            if last:
                cur[tok] = value
                return
            if tok not in cur or cur[tok] is None:
                next_kind = tokens[i + 1][0]
                cur[tok] = [] if next_kind == "index" else {}
            cur = cur[tok]
        else:
            idx = tok
            while len(cur) <= idx:
                cur.append(None)
            if last:
                cur[idx] = value
                return
            if cur[idx] is None:
                next_kind = tokens[i + 1][0]
                cur[idx] = [] if next_kind == "index" else {}
            cur = cur[idx]


def apply_overrides(cfg_dict: Dict[str, Any], overrides: List[str]) -> Dict[str, Any]:
    for item in overrides or []:
        if "=" not in item:
            continue
        key, raw_val = item.split("=", 1)
        value = parse_override_value(raw_val)
        set_by_path(cfg_dict, key, value)
    return cfg_dict


def load_config_yaml(
    config_path: str, overrides: Optional[List[str]] = None
) -> Tuple[Config, str, Dict[str, Any]]:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg_dict = yaml.safe_load(f)

    if overrides:
        cfg_dict = apply_overrides(cfg_dict, overrides)

    cfg = Config(
        data=DataConfig(**cfg_dict["data"]),
        model=ModelConfig(**cfg_dict["model"]),
        train=TrainConfig(**cfg_dict["train"]),
    )
    return cfg, config_path, cfg_dict
