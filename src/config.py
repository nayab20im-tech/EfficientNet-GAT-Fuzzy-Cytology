from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict
import json


@dataclass
class ExperimentConfig:
    dataset_root: str = "/kaggle/input/datasets/akshaykrishnan/sipakmed5/sipakmed_5"
    output_dir: str = "/kaggle/working/enhanced_cnn_gat_fuzzy_results"
    image_size: int = 224
    batch_size: int = 16
    num_folds: int = 5
    epochs: int = 14
    backbone_lr: float = 8e-5
    head_lr: float = 4e-4
    weight_decay: float = 1e-4
    num_workers: int = 2
    patience: int = 4
    label_smoothing: float = 0.05
    fuzzy_reward: float = 0.10
    seed: int = 42
    pretrained: bool = True

    @classmethod
    def from_json(cls, path: str) -> "ExperimentConfig":
        data: Dict[str, Any] = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(**data)

    def save(self, path: str) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
