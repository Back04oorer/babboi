from __future__ import annotations

import json
import zipfile

from src.actions import ACTION_TYPE_TO_INDEX, IGNORE_INDEX
from src.dataset import MJAIIterableDataset, load_index_bundle
from src.index_builder import BatchJob, build_index_for_batch, build_index_for_game, write_index
from src.mjai_io import GameArchiveMember


def _write_member(zip_path, inner_name: str, events: list[dict]) -> None:
    payload = "\n".join(json.dumps(event, ensure_ascii=True) for event in events)
    with zipfile.ZipFile(zip_path, "a") as archive:
        archive.writestr(inner_name, payload)


def _tsumo_game() -> list[dict]:
    return [
        {"type": "start_game"},
        {
            "type": "start_kyoku",
            "bakaze": "E",
            "kyoku": 1,
            "honba": 0,
            "kyotaku": 0,
            "oya": 0,
            "scores": [25000, 25000, 25000, 25000],
            "dora_marker": "1m",
            "tehais": [
                ["1m", "2m", "3m", "1p", "2p", "3p", "1s", "2s", "3s", "E", "E", "E", "P"],
                ["1m", "1m", "1p", "1p", "1s", "1s", "S", "S", "W", "W", "N", "N", "P"],
                ["2m", "2m", "2p", "2p", "2s", "2s", "E", "E", "F", "F", "C", "C", "P"],
                ["3m", "3m", "3p", "3p", "3s", "3s", "S", "S", "W", "W", "N", "N", "F"],
            ],
        },
        {"type": "tsumo", "actor": 0, "pai": "P"},
        {"type": "hora", "actor": 0, "target": 0, "pai": "P"},
    ]


def _weighted_tsumo_game() -> list[dict]:
    events = _tsumo_game()
    events[-1] = {"type": "hora", "actor": 0, "target": 0, "pai": "P", "deltas": [3000, -1000, -1000, -1000]}
    events.extend([{ "type": "end_kyoku" }, { "type": "end_game" }])
    return events


def _pass_then_discard_game() -> list[dict]:
    return [
        {"type": "start_game"},
        {
            "type": "start_kyoku",
            "bakaze": "E",
            "kyoku": 1,
            "honba": 0,
            "kyotaku": 0,
            "oya": 0,
            "scores": [25000, 25000, 25000, 25000],
            "dora_marker": "1m",
            "tehais": [
                ["1m", "1m", "1m", "1m", "2m", "2m", "2m", "2m", "3m", "3m", "3m", "3m", "4m"],
                ["2p", "3p", "5m", "6m", "7m", "8m", "9m", "E", "S", "W", "N", "P", "F"],
                ["3m", "4m", "5m", "6m", "7m", "8m", "9m", "E", "S", "W", "N", "P", "F"],
                ["4m", "5m", "6m", "7m", "8m", "9m", "E", "S", "W", "N", "P", "F", "C"],
            ],
        },
        {"type": "tsumo", "actor": 0, "pai": "1p"},
        {"type": "dahai", "actor": 0, "pai": "1p", "tsumogiri": True},
        {"type": "none", "actor": 1},
        {"type": "tsumo", "actor": 1, "pai": "C"},
        {"type": "dahai", "actor": 1, "pai": "C", "tsumogiri": True},
    ]


def test_dataset_can_build_samples_from_small_archive(tmp_path):
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    zip_path = raw_dir / "2018.zip"
    _write_member(zip_path, "game_tsumo.mjson", _tsumo_game())
    _write_member(zip_path, "game_pass.mjson", _pass_then_discard_game())

    members = [
        GameArchiveMember(year=2018, zip_path=zip_path, zip_rel_path="2018.zip", inner_file_name="game_pass.mjson"),
        GameArchiveMember(year=2018, zip_path=zip_path, zip_rel_path="2018.zip", inner_file_name="game_tsumo.mjson"),
    ]

    game_rows = []
    decision_rows = []
    decision_id = 0
    for member in members:
        game_row, decisions, decision_id = build_index_for_game(member, decision_id)
        game_rows.append(game_row)
        decision_rows.extend(decisions)

    index_root = tmp_path / "index" / "mjai_index.parquet"
    write_index(
        index_root=index_root,
        game_rows=game_rows,
        decision_rows=decision_rows,
        manifest={"num_games": len(game_rows), "num_decisions": len(decision_rows)},
    )

    bundle = load_index_bundle(index_root=index_root, years=[2018])
    assert not bundle.games.empty
    assert not bundle.decisions.empty

    limited_bundle = load_index_bundle(index_root=index_root, years=[2018], max_games=1)
    assert limited_bundle.games.shape[0] == 1
    assert limited_bundle.decisions["game_id"].nunique() == 1

    dataset = MJAIIterableDataset(
        index_root=index_root,
        data_dir=raw_dir,
        years=[2018],
        cache_games=4,
        shuffle=False,
        max_games=1,
    )
    samples = list(dataset)

    assert samples
    assert len({sample['game_id'] for sample in samples}) == 1
    sample = samples[0]
    assert sample["features"].ndim == 1
    assert sample["river_tile_ids"].shape[0] == 96
    assert sample["river_valid_mask"].shape[0] == 96
    assert sample["action_type_mask"].shape[0] == 8
    assert sample["discard_mask"].shape[0] == 34


def _stale_self_window_game() -> list[dict]:
    return [
        {"type": "start_game"},
        {
            "type": "start_kyoku",
            "bakaze": "E",
            "kyoku": 1,
            "honba": 0,
            "kyotaku": 0,
            "oya": 0,
            "scores": [25000, 25000, 25000, 25000],
            "dora_marker": "1m",
            "tehais": [
                ["2m", "3m", "1p", "9p", "1s", "4s", "5s", "8s", "9s", "W", "N", "F", "C"],
                ["1m"] * 13,
                ["2m"] * 13,
                ["3m"] * 13,
            ],
        },
        {"type": "tsumo", "actor": 0, "pai": "P"},
        {"type": "ryukyoku", "deltas": [0, 0, 0, 0]},
        {"type": "end_kyoku"},
        {
            "type": "start_kyoku",
            "bakaze": "S",
            "kyoku": 1,
            "honba": 1,
            "kyotaku": 0,
            "oya": 0,
            "scores": [25000, 25000, 25000, 25000],
            "dora_marker": "1s",
            "tehais": [
                ["4m", "9m", "6p", "7p", "1s", "3s", "5sr", "7s", "8s", "9s", "S", "P", "F"],
                ["1m"] * 13,
                ["2m"] * 13,
                ["3m"] * 13,
            ],
        },
        {"type": "tsumo", "actor": 0, "pai": "S"},
        {"type": "dahai", "actor": 0, "pai": "S", "tsumogiri": True},
    ]


def test_index_builder_closes_stale_self_window_at_round_end(tmp_path):
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    zip_path = raw_dir / "2022.zip"
    _write_member(zip_path, "stale_self_window.mjson", _stale_self_window_game())

    member = GameArchiveMember(
        year=2022,
        zip_path=zip_path,
        zip_rel_path="2022.zip",
        inner_file_name="stale_self_window.mjson",
    )
    _, decisions, _ = build_index_for_game(member, 0)

    assert len(decisions) == 1
    only = decisions[0]

    assert only["trigger_event_index"] == 6
    assert only["label_action_type"] == ACTION_TYPE_TO_INDEX["discard"]


def test_dataset_skips_visible_state_anomaly(tmp_path, monkeypatch):
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    zip_path = raw_dir / "2018.zip"
    _write_member(zip_path, "game_tsumo.mjson", _tsumo_game())

    member = GameArchiveMember(
        year=2018,
        zip_path=zip_path,
        zip_rel_path="2018.zip",
        inner_file_name="game_tsumo.mjson",
    )
    game_row, decisions, _ = build_index_for_game(member, 0)

    index_root = tmp_path / "index" / "mjai_index.parquet"
    write_index(
        index_root=index_root,
        game_rows=[game_row],
        decision_rows=decisions,
        manifest={"num_games": 1, "num_decisions": len(decisions)},
    )

    dataset = MJAIIterableDataset(
        index_root=index_root,
        data_dir=raw_dir,
        years=[2018],
        cache_games=2,
        shuffle=False,
    )

    from src.state import VisibleState

    original_apply_event = VisibleState.apply_event

    def faulty_apply_event(self, event):
        if event.get("type") == "tsumo":
            raise ValueError("synthetic visible-state failure")
        return original_apply_event(self, event)

    monkeypatch.setattr(VisibleState, "apply_event", faulty_apply_event)

    assert list(dataset) == []


def test_build_index_for_batch_matches_sequential(tmp_path):
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    zip_path = raw_dir / "2018.zip"
    _write_member(zip_path, "game_tsumo.mjson", _tsumo_game())
    _write_member(zip_path, "game_pass.mjson", _pass_then_discard_game())

    members = [
        GameArchiveMember(year=2018, zip_path=zip_path, zip_rel_path="2018.zip", inner_file_name="game_pass.mjson"),
        GameArchiveMember(year=2018, zip_path=zip_path, zip_rel_path="2018.zip", inner_file_name="game_tsumo.mjson"),
    ]

    sequential_game_rows = []
    sequential_decision_rows = []
    decision_id = 0
    for member in members:
        game_row, decisions, decision_id = build_index_for_game(member, decision_id)
        sequential_game_rows.append(game_row)
        sequential_decision_rows.extend(decisions)

    batch_job = BatchJob(
        archive_index=1,
        num_archives=1,
        zip_path=str(zip_path),
        zip_rel_path="2018.zip",
        year=2018,
        member_names=[member.inner_file_name for member in members],
        archive_total_games=len(members),
        archive_batch_end=len(members),
    )
    batch_result = build_index_for_batch(batch_job)

    assert batch_result["game_rows"] == sequential_game_rows
    assert batch_result["decision_rows"] == sequential_decision_rows


def test_dataset_adds_outcome_rank_sample_weights(tmp_path):
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    zip_path = raw_dir / "2018.zip"
    _write_member(zip_path, "weighted_tsumo.mjson", _weighted_tsumo_game())

    member = GameArchiveMember(
        year=2018,
        zip_path=zip_path,
        zip_rel_path="2018.zip",
        inner_file_name="weighted_tsumo.mjson",
    )
    game_row, decisions, _ = build_index_for_game(member, 0)

    index_root = tmp_path / "index" / "mjai_index.parquet"
    write_index(
        index_root=index_root,
        game_rows=[game_row],
        decision_rows=decisions,
        manifest={"num_games": 1, "num_decisions": len(decisions)},
    )

    dataset = MJAIIterableDataset(
        index_root=index_root,
        data_dir=raw_dir,
        years=[2018],
        cache_games=2,
        shuffle=False,
        outcome_rank_weights=[1.3, 1.1, 0.7, 0.4],
    )
    samples = list(dataset)

    assert samples
    assert {sample["player_id"] for sample in samples} == {0}
    assert {sample["sample_weight"] for sample in samples} == {1.3}
