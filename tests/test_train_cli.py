from __future__ import annotations

import pytest

from src.train import parse_args


BASE_ARGS = [
    "--index",
    "data/index/mjai_index.parquet",
    "--data_dir",
    "data/raw_mjai",
    "--output_dir",
    "runs/test",
    "--train_years",
    "2022",
    "--val_years",
    "2024",
]


def test_parse_args_accepts_init_checkpoint() -> None:
    args = parse_args(BASE_ARGS + ["--init_checkpoint", "runs/old/latest.pt"])

    assert args.init_checkpoint == "runs/old/latest.pt"
    assert args.resume is None


def test_parse_args_rejects_resume_with_init_checkpoint() -> None:
    with pytest.raises(SystemExit):
        parse_args(BASE_ARGS + ["--resume", "runs/current/latest.pt", "--init_checkpoint", "runs/old/latest.pt"])


def test_parse_args_accepts_outcome_rank_weights() -> None:
    args = parse_args(BASE_ARGS + ["--outcome_rank_weights", "1.3", "1.1", "0.7", "0.4"])

    assert args.outcome_rank_weights == [1.3, 1.1, 0.7, 0.4]


def test_parse_args_rejects_negative_outcome_rank_weight() -> None:
    with pytest.raises(SystemExit):
        parse_args(BASE_ARGS + ["--outcome_rank_weights", "1.3", "1.1", "0.7", "-0.4"])
