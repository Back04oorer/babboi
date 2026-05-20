from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ModelConfig:
    input_dim: int
    hidden_dim: int = 512
    num_blocks: int = 4
    dropout: float = 0.1


@dataclass
class TrainConfig:
    index_root: str
    data_dir: str
    output_dir: str
    train_years: list[int]
    val_years: list[int]
    max_train_games: int | None = None
    max_val_games: int | None = None
    epochs: int = 3
    batch_size: int = 2048
    num_workers: int = 8
    prefetch_factor: int = 4
    persistent_workers: bool = True
    log_every_batches: int = 20
    save_every_minutes: float = 30.0
    lr: float = 3.0e-4
    weight_decay: float = 1.0e-4
    precision: str = "bf16"
    cache_games: int = 256
    save_keep_last_k: int = 3
    seed: int = 7
    use_class_weights: bool = True
    resume: str | None = None
    init_checkpoint: str | None = None
    outcome_rank_weights: list[float] | None = None
