from __future__ import annotations

from pathlib import Path

from riichienv.game_mode import GameType

from src.selfplay import GREEDY_AGENT_ID, RANDOM_AGENT_ID, SelfPlayService
from src.tournament import run_tournament


def test_run_tournament_returns_seat_statistics():
    repo_root = Path(__file__).resolve().parents[1]
    service = SelfPlayService(repo_root=repo_root, max_saved_simulations=1)

    summary = run_tournament(
        service=service,
        player_specs=[RANDOM_AGENT_ID, GREEDY_AGENT_ID, GREEDY_AGENT_ID, GREEDY_AGENT_ID],
        matches=2,
        seed_base=0,
        game_mode=GameType.YON_HANCHAN,
        report_every=0,
    )

    assert summary["matches"] == 2
    assert summary["players"][0] == RANDOM_AGENT_ID
    assert len(summary["seat_results"]) == 4
    east = summary["seat_results"][0]
    assert east["seat"] == "East"
    assert east["agent"] == RANDOM_AGENT_ID
    assert sum(east["rank_histogram"].values()) == 2



def test_run_tournament_rotates_seats_across_participants():
    repo_root = Path(__file__).resolve().parents[1]
    service = SelfPlayService(repo_root=repo_root, max_saved_simulations=1)

    summary = run_tournament(
        service=service,
        player_specs=[RANDOM_AGENT_ID, GREEDY_AGENT_ID, GREEDY_AGENT_ID, GREEDY_AGENT_ID],
        matches=4,
        seed_base=10,
        game_mode=GameType.YON_HANCHAN,
        report_every=0,
        rotate_seats=True,
    )

    assert summary["rotate_seats"] is True
    assert len(summary["participant_results"]) == 4

    primary = summary["participant_results"][0]
    assert primary["input_slot"] == "East"
    assert primary["agent"] == RANDOM_AGENT_ID
    assert primary["seat_histogram"] == {"East": 1, "South": 1, "West": 1, "North": 1}

    east_seat = summary["seat_results"][0]
    assert east_seat["agent"] is None
    assert sum(east_seat["participant_histogram"].values()) == 4



def test_run_tournament_parallel_workers():
    repo_root = Path(__file__).resolve().parents[1]
    service = SelfPlayService(repo_root=repo_root, max_saved_simulations=1, device="cpu")

    summary = run_tournament(
        service=service,
        player_specs=[RANDOM_AGENT_ID, GREEDY_AGENT_ID, GREEDY_AGENT_ID, GREEDY_AGENT_ID],
        matches=4,
        seed_base=20,
        game_mode=GameType.YON_HANCHAN,
        report_every=0,
        rotate_seats=True,
        show_progress=False,
        num_workers=2,
        chunk_matches=1,
        worker_device="cpu",
    )

    assert summary["matches"] == 4
    primary = summary["participant_results"][0]
    assert primary["seat_histogram"] == {"East": 1, "South": 1, "West": 1, "North": 1}
