from __future__ import annotations

from dataclasses import dataclass
import torch


@dataclass
class ExperimentConfig:
    model_name: str = "gpt2-small"
    prepend_bos: bool = False
    max_subjects: int = 14
    max_pairs: int = 24
    seed: int = 42
    output_dir: str = "outputs"
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
