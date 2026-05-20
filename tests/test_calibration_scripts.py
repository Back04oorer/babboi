from __future__ import annotations

import pytest
import torch

from src.actions import ACTION_TYPE_TO_INDEX, CALL_DETAIL_TO_INDEX
from src.calibrated_tournament import CalibrationMargins, parse_calibrate_participants, signature_scores
from src.calibration_search import objective_from_result, parse_candidate
from src.selfplay import ActionSignature


def test_signature_scores_penalize_only_calibrated_action_types() -> None:
    logits = {
        "action_type": torch.zeros(1, 8),
        "discard": torch.arange(34, dtype=torch.float32).unsqueeze(0),
        "call_detail": torch.arange(6, dtype=torch.float32).unsqueeze(0),
    }
    margins = CalibrationMargins(chi=0.8, pon=0.5, kan=1.5, riichi=0.3)

    chi = ActionSignature(action_type=ACTION_TYPE_TO_INDEX["chi"], call_detail=CALL_DETAIL_TO_INDEX["chi"])
    raw, penalty, adjusted = signature_scores(logits, chi, margins)
    assert raw == 1.0
    assert penalty == pytest.approx(0.8)
    assert adjusted == pytest.approx(0.2)

    discard = ActionSignature(action_type=ACTION_TYPE_TO_INDEX["discard"], discard_tile=5)
    raw, penalty, adjusted = signature_scores(logits, discard, margins)
    assert raw == 5.0
    assert penalty == 0.0
    assert adjusted == 5.0


def test_parse_calibrate_participants_aliases() -> None:
    assert parse_calibrate_participants(None) == {0}
    assert parse_calibrate_participants(["east", "north"]) == {0, 3}
    assert parse_calibrate_participants(["all"]) == {0, 1, 2, 3}

    with pytest.raises(ValueError):
        parse_calibrate_participants(["dealer"])


def test_parse_candidate_supports_named_and_positional_specs() -> None:
    named = parse_candidate("medium:chi=1.0,pon=0.5,kan=1.5,reach=0.25")
    assert named.name == "medium"
    assert named.margins.as_dict() == {"chi": 1.0, "pon": 0.5, "kan": 1.5, "riichi": 0.25}

    positional = parse_candidate("light:0.5,0.3,1.0,0.2")
    assert positional.name == "light"
    assert positional.margins.as_dict() == {"chi": 0.5, "pon": 0.3, "kan": 1.0, "riichi": 0.2}


def test_objective_from_result_penalizes_last_and_rewards_top2() -> None:
    result = {"avg_rank": 2.4, "last_rate": 0.25, "top2_rate": 0.55}
    assert objective_from_result(result, last_weight=0.8, top2_weight=0.2) == pytest.approx(2.49)
