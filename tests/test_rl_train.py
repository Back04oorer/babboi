from __future__ import annotations

import torch

from src.selfplay import ActionSignature
from src.rl_train import (
    action_scores_from_logits,
    kl_to_anchor_loss,
    load_rank_curve_history,
    normalize_agent_spec,
    rolling_avg_ranks,
    terminal_rewards,
    write_rank_curve_svg,
)


def test_terminal_rewards_mix_rank_and_score():
    rewards = terminal_rewards([30000, 25000, 20000, 15000], [1, 2, 3, 4], score_reward_weight=0.1)

    assert rewards == [1.05, 0.3, -0.35, -1.1]


def test_normalize_agent_spec_aliases():
    assert normalize_agent_spec("current") == "current"
    assert normalize_agent_spec("self") == "current"
    assert normalize_agent_spec("random") == "__random__"
    assert normalize_agent_spec("greedy") == "__greedy_efficiency__"
    assert normalize_agent_spec("mortal") == "__mortal__"
    assert normalize_agent_spec("runs/foo/latest.pt") == "runs/foo/latest.pt"


def test_action_scores_add_relevant_heads():
    logits = {
        "action_type": torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]]),
        "discard": torch.arange(34, dtype=torch.float32).unsqueeze(0),
        "call_detail": torch.arange(6, dtype=torch.float32).unsqueeze(0) * 10.0,
    }
    signatures = [
        ActionSignature(action_type=0, discard_tile=3),
        ActionSignature(action_type=3, call_detail=4),
        ActionSignature(action_type=4, discard_tile=5),
        ActionSignature(action_type=7),
    ]

    scores = action_scores_from_logits(logits, signatures)

    assert torch.equal(scores, torch.tensor([4.0, 44.0, 10.0, 8.0]))


def test_kl_to_anchor_loss_is_zero_for_matching_scores():
    scores = torch.tensor([0.0, 1.0, 2.0])

    loss = kl_to_anchor_loss(scores, scores)

    assert torch.isclose(loss, torch.tensor(0.0), atol=1.0e-6)


def test_kl_to_anchor_loss_penalizes_policy_drift():
    policy_scores = torch.tensor([0.0, 2.0])
    anchor_scores = torch.tensor([2.0, 0.0])

    loss = kl_to_anchor_loss(policy_scores, anchor_scores)

    assert loss > 1.0


def test_rank_curve_svg_overwrites_single_file(tmp_path):
    path = tmp_path / "rank_curve.svg"
    path.write_text("old", encoding="utf-8")
    rows = [
        {"update": 1, "cumulative_matches": 8, "current_player_matches": 8, "current_avg_rank": 3.0},
        {"update": 2, "cumulative_matches": 16, "current_player_matches": 8, "current_avg_rank": 2.0},
    ]

    write_rank_curve_svg(path, rows, rolling_window_matches=40)

    content = path.read_text(encoding="utf-8")
    assert content.startswith("<svg")
    assert "RL current-policy rank curve" in content
    assert "old" not in content


def test_rank_curve_history_loader_and_rolling_average(tmp_path):
    log_path = tmp_path / "train_log.jsonl"
    log_path.write_text(
        '{"update": 1, "cumulative_matches": 8, "current_player_matches": 8, "current_avg_rank": 3.0}\n'
        '{"update": 2, "cumulative_matches": 16, "current_player_matches": 8, "current_avg_rank": 2.0}\n',
        encoding="utf-8",
    )

    rows = load_rank_curve_history(log_path)

    assert len(rows) == 2
    assert rolling_avg_ranks(rows, window_matches=40) == [3.0, 2.5]
