from __future__ import annotations

from src.state import VisibleState


def _start_kyoku_event():
    return {
        "type": "start_kyoku",
        "bakaze": "E",
        "kyoku": 1,
        "honba": 0,
        "kyotaku": 0,
        "oya": 0,
        "scores": [25000, 25000, 25000, 25000],
        "dora_marker": "1m",
        "tehais": [
            ["1m", "1m", "1m", "1m", "2m", "2m", "2m", "3m", "3m", "3m", "4p", "4p", "5p"],
            ["2p", "3p", "4p", "5p", "6p", "7p", "8p", "9p", "E", "S", "W", "N", "P"],
            ["1s", "1s", "2s", "2s", "3s", "3s", "4s", "4s", "5s", "5s", "F", "F", "C"],
            ["6m", "6m", "7m", "7m", "8m", "8m", "9m", "9m", "E", "E", "S", "S", "C"],
        ],
    }


def test_replay_does_not_leak_other_players_concealed_tiles():
    state = VisibleState(player_id=1)
    state.apply_event({"type": "start_game"})
    state.apply_event(_start_kyoku_event())

    assert state.hand_counts.sum() == 13
    assert state.discard_matrix.sum() == 0
    assert state.meld_matrix.sum() == 0

    state.apply_event({"type": "tsumo", "actor": 0, "pai": "9s"})

    assert state.hand_counts.sum() == 13
    assert state.discard_matrix.sum() == 0
    assert state.meld_matrix.sum() == 0


def test_state_updates_for_basic_events():
    state = VisibleState(player_id=0)
    state.apply_event({"type": "start_game"})
    state.apply_event(_start_kyoku_event())

    state.apply_event({"type": "tsumo", "actor": 0, "pai": "5p"})
    assert state.hand_counts.sum() == 14

    state.apply_event({"type": "dahai", "actor": 0, "pai": "5p", "tsumogiri": True})
    assert state.hand_counts.sum() == 13
    assert state.discard_matrix[0].sum() == 1

    state.apply_event({"type": "reach", "actor": 0})
    state.apply_event({"type": "reach_accepted", "actor": 0, "scores": [24000, 25000, 25000, 25000]})
    assert state.riichi_flags.tolist() == [1, 0, 0, 0]
    assert state.ippatsu_eligible

    state.apply_event({"type": "pon", "actor": 1, "target": 0, "pai": "5p", "consumed": ["5p", "5p"]})
    assert state.meld_matrix[1].sum() == 3

    state.apply_event({"type": "ankan", "actor": 0, "consumed": ["1m", "1m", "1m", "1m"]})
    assert state.own_meld_counts.sum() == 4
    assert state.menzen

    state.apply_event({"type": "kakan", "actor": 1, "pai": "5p", "consumed": ["5p"]})
    assert state.meld_matrix[1].sum() == 4

    state.apply_event({"type": "hora", "actor": 1, "target": 1, "pai": "3m", "scores": [23000, 27000, 25000, 25000]})
    assert state.scores.tolist() == [23000, 27000, 25000, 25000]

    state.apply_event({"type": "ryukyoku", "scores": [23500, 26500, 25000, 25000]})
    assert state.scores.tolist() == [23500, 26500, 25000, 25000]


def test_self_kakan_only_consumes_added_tile_from_hand():
    state = VisibleState(player_id=0)
    state.apply_event({"type": "start_game"})
    state.apply_event(_start_kyoku_event())

    state.apply_event({"type": "pon", "actor": 0, "target": 1, "pai": "3m", "consumed": ["3m", "3m"]})
    assert state.hand_counts.sum() == 11

    state.apply_event({"type": "tsumo", "actor": 0, "pai": "3m"})
    assert state.hand_counts.sum() == 12

    state.apply_event({"type": "kakan", "actor": 0, "pai": "3m", "consumed": ["3m"]})
    assert state.hand_counts.sum() == 11
    assert state.own_meld_counts.sum() == 4
    assert state.meld_matrix[0].sum() == 4


def test_state_records_ordered_discards_with_red_and_riichi_flags():
    state = VisibleState(player_id=0)
    state.apply_event({"type": "start_game"})
    state.apply_event(_start_kyoku_event())

    state.apply_event({"type": "dahai", "actor": 2, "pai": "5sr", "tsumogiri": True})
    state.apply_event({"type": "reach", "actor": 2})
    state.apply_event({"type": "dahai", "actor": 2, "pai": "C", "tsumogiri": False})

    sequence = state.public_players[2].discard_sequence
    assert len(sequence) == 2
    assert sequence[0].tile34 == 22
    assert sequence[0].is_red
    assert sequence[0].tsumogiri
    assert not sequence[0].riichi_declared
    assert sequence[1].tile34 == 33
    assert not sequence[1].is_red
    assert not sequence[1].tsumogiri
    assert sequence[1].riichi_declared
