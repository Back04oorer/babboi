from __future__ import annotations

from riichienv import RiichiEnv

from src.actions import ACTION_TYPE_TO_INDEX, CALL_DETAIL_TO_INDEX, build_legal_action_mask
from src.utils import tile_to_34


def test_discard_mask_does_not_allow_missing_tiles():
    env = RiichiEnv()
    events = [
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
                ["1m", "2m", "3m", "1p", "2p", "3p", "1s", "2s", "3s", "E", "E", "P", "P"],
                ["1m"] * 13,
                ["2m"] * 13,
                ["3m"] * 13,
            ],
        },
        {"type": "tsumo", "actor": 0, "pai": "F"},
    ]
    for event in events:
        env.apply_event(event)
    observation = env.get_observation(0)
    mask = build_legal_action_mask(observation)

    assert mask.action_type[ACTION_TYPE_TO_INDEX["discard"]]
    assert mask.discard_tile[tile_to_34("F")]
    assert not mask.discard_tile[tile_to_34("9m")]


def test_response_mask_contains_legal_call_and_pass():
    env = RiichiEnv()
    events = [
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
    ]
    for event in events:
        env.apply_event(event)
    observation = env.get_observation(1)
    mask = build_legal_action_mask(observation)

    assert mask.action_type[ACTION_TYPE_TO_INDEX["chi"]]
    assert mask.action_type[ACTION_TYPE_TO_INDEX["pass"]]
    assert mask.call_detail[CALL_DETAIL_TO_INDEX["chi"]]
