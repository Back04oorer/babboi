from __future__ import annotations

from pathlib import Path
import json
import re
import shlex
import sys

from riichienv.game_mode import GameType

from src.selfplay import (
    GREEDY_AGENT_ID,
    HUMAN_AGENT_ID,
    MORTAL_AGENT_ID,
    RANDOM_AGENT_ID,
    ExternalMjaiPolicy,
    SelfPlayService,
    game_mode_name,
    normalize_game_mode,
    _match_external_payload_to_legal_action,
)


def test_game_mode_helpers_support_gui_modes():
    assert normalize_game_mode("hanchan") == GameType.YON_HANCHAN
    assert normalize_game_mode("tonpu") == GameType.YON_TONPUSEN
    assert game_mode_name(GameType.YON_IKKYOKU) == "ikkyoku"


def test_random_selfplay_generates_replay():
    repo_root = Path(__file__).resolve().parents[1]
    service = SelfPlayService(repo_root=repo_root, max_saved_simulations=2)
    record = service.run_match([RANDOM_AGENT_ID] * 4, seed=0)

    assert record.step_count > 0
    assert record.event_count > 0
    assert record.game_mode == "ikkyoku"
    assert record.to_summary()["game_mode"] == "ikkyoku"
    assert len(record.mjai_log) == record.event_count
    assert 'RiichiEnv3DViewer' in record.viewer_html
    assert service.simulations.get(record.simulation_id) is record


def test_interactive_human_match_starts_and_masks_opponent_hands():
    repo_root = Path(__file__).resolve().parents[1]
    service = SelfPlayService(repo_root=repo_root, max_saved_simulations=2, device="cpu")

    state = service.start_interactive_match([RANDOM_AGENT_ID] * 4, human_seat=0, seed=0)

    assert state["players"][0] == HUMAN_AGENT_ID
    assert state["game_mode"] == "ikkyoku"
    assert state["pending_player"] == 0
    assert state["legal_actions"]
    assert 'RiichiEnv3DViewer' in state["viewer_html"]
    assert f"const initialStep = {state['event_count'] - 1};" in state["viewer_html"]
    assert "const freeze = false;" in state["viewer_html"]
    assert state["final_scores"] == [25000, 25000, 25000, 25000]
    log_match = re.search(r"const logData = (.*?);\n", state["viewer_html"], re.S)
    assert log_match is not None
    viewer_log = json.loads(log_match.group(1))
    viewer_start_kyoku = next(event for event in viewer_log if event.get("type") == "start_kyoku")
    for seat, hand in enumerate(viewer_start_kyoku["tehais"]):
        if seat == 0:
            assert any(tile != "?" for tile in hand)
        else:
            assert all(tile == "?" for tile in hand)

    match = service.interactive_matches.get(state["match_id"])
    masked = service._masked_events_for_player(match.env.mjai_log, player_id=0, start_offset=0)
    start_kyoku = next(event for event in masked if event.get("type") == "start_kyoku")
    for seat, hand in enumerate(start_kyoku["tehais"]):
        if seat == 0:
            assert any(tile != "?" for tile in hand)
        else:
            assert all(tile == "?" for tile in hand)

    next_state = service.submit_interactive_action(state["match_id"], state["legal_actions"][0]["index"])
    assert next_state["event_count"] > state["event_count"]
    assert f"const initialStep = {next_state['event_count'] - 1};" in next_state["viewer_html"]
    assert next_state["pending_player"] is None
    assert next_state["legal_actions"] == []
    assert next_state["can_step"] is True
    assert next_state["final_scores"]

    stepped_state = service.step_interactive_match(state["match_id"])
    assert stepped_state["event_count"] > next_state["event_count"]
    assert stepped_state["step_count"] == next_state["step_count"] + 1
    assert f"const initialStep = {stepped_state['event_count'] - 1};" in stepped_state["viewer_html"]
    assert any(
        label.startswith(("南家:", "西家:", "北家:"))
        for label in stepped_state["recent_public_actions"]
    )


def test_greedy_selfplay_generates_replay_and_is_listed():
    repo_root = Path(__file__).resolve().parents[1]
    service = SelfPlayService(repo_root=repo_root, max_saved_simulations=2)

    option_values = {option["value"] for option in service.checkpoint_options()}
    assert GREEDY_AGENT_ID in option_values

    record = service.run_match([GREEDY_AGENT_ID] * 4, seed=1)
    assert record.step_count > 0
    assert record.event_count > 0
    assert 'RiichiEnv3DViewer' in record.viewer_html


def test_external_mjai_agent_masks_hidden_information_and_runs(tmp_path, monkeypatch):
    bot_path = tmp_path / "fake_mortal_bot.py"
    bot_path.write_text(
        """import json
import sys

player_id = int(sys.argv[1])

while True:
    line = sys.stdin.readline()
    if not line:
        break
    event = json.loads(line)
    event_type = event.get("type")
    if event_type == "start_kyoku":
        for seat, hand in enumerate(event.get("tehais", [])):
            if seat != player_id and any(tile != "?" for tile in hand):
                raise SystemExit("hidden hand leaked")
    elif event_type == "tsumo":
        actor = event.get("actor")
        pai = event.get("pai")
        if actor != player_id and pai != "?":
            raise SystemExit("hidden tsumo leaked")
        if actor == player_id:
            print(json.dumps({"type": "dahai", "actor": player_id, "pai": pai, "tsumogiri": True}), flush=True)
""",
        encoding="utf-8",
    )

    command = f"{shlex.quote(sys.executable)} {shlex.quote(str(bot_path))} {{seat}}"
    monkeypatch.setenv("MAJIANG_MORTAL_COMMAND", command)

    repo_root = Path(__file__).resolve().parents[1]
    service = SelfPlayService(repo_root=repo_root, max_saved_simulations=2, device="cpu")

    option_values = {option["value"] for option in service.checkpoint_options()}
    assert MORTAL_AGENT_ID in option_values

    from riichienv import ActionType, RiichiEnv

    env = RiichiEnv(seed=3)
    obs_map = env.reset(seed=3)
    masked = service._masked_events_for_player(env.mjai_log, player_id=1, start_offset=0)

    assert masked[0]["type"] == "start_game"
    assert masked[0]["id"] == 1
    start_kyoku = masked[1]
    assert start_kyoku["type"] == "start_kyoku"
    for seat, hand in enumerate(start_kyoku["tehais"]):
        if seat == 1:
            assert any(tile != "?" for tile in hand)
        else:
            assert all(tile == "?" for tile in hand)
    assert masked[2]["type"] == "tsumo"
    assert masked[2]["actor"] == 0
    assert masked[2]["pai"] == "?"

    own_batch = service._masked_events_for_player(env.mjai_log, player_id=0, start_offset=0)
    agent = ExternalMjaiPolicy(spec=service._external_agent_spec_by_id(MORTAL_AGENT_ID), seat_index=0)
    try:
        action, meta = agent.choose_action(obs_map[0], None, mjai_events=own_batch)
    finally:
        agent.close()
    assert action.action_type == ActionType.DISCARD


class _DummyAction:
    def __init__(self, action_type, payload):
        self.action_type = action_type
        self._payload = payload

    def to_mjai(self):
        return self._payload


def test_external_mjai_ankan_without_pai_matches_legal_action():
    from riichienv import ActionType

    legal_action = _DummyAction(
        ActionType.ANKAN,
        {"type": "ankan", "actor": 1, "consumed": ["F", "F", "F", "F"], "pai": "F"},
    )
    payload = {
        "type": "ankan",
        "actor": 1,
        "consumed": ["F", "F", "F", "F"],
        "meta": {"mask_bits": 123},
    }

    matched = _match_external_payload_to_legal_action(payload, [legal_action])
    assert matched is legal_action


def test_external_mjai_ankan_without_pai_matches_red_five_legal_action():
    from riichienv import ActionType

    legal_action = _DummyAction(
        ActionType.ANKAN,
        {"type": "ankan", "actor": 3, "consumed": ["5mr", "5m", "5m", "5m"], "pai": "5mr"},
    )
    payload = {
        "type": "ankan",
        "actor": 3,
        "consumed": ["5mr", "5m", "5m", "5m"],
        "meta": {"mask_bits": 123},
    }

    matched = _match_external_payload_to_legal_action(payload, [legal_action])
    assert matched is legal_action


def test_external_mjai_ryukyoku_without_actor_matches_legal_action():
    from riichienv import ActionType

    legal_action = _DummyAction(ActionType.KYUSHU_KYUHAI, {"type": "ryukyoku", "actor": 2})
    payload = {
        "type": "ryukyoku",
        "meta": {"mask_bits": 17598326998537},
    }

    matched = _match_external_payload_to_legal_action(payload, [legal_action])
    assert matched is legal_action


def test_masked_viewer_js_removes_unknown_tiles_for_public_actions():
    import base64
    import gzip

    from src.selfplay import riichienv_viewer

    compressed_b64, _viewer_hash = riichienv_viewer._get_viewer_js_compressed_base64()
    viewer_js = gzip.decompress(base64.b64decode(compressed_b64)).decode("utf-8")

    assert 'o<0&&(o=t.hand.indexOf("?"))' in viewer_js
    assert 'n<0&&(n=t.hand.indexOf("?"))' in viewer_js
    assert 's<0&&(s=t.hand.indexOf("?"))' in viewer_js
    assert 'r<0&&(r=t.hand.indexOf("?"))' in viewer_js
    assert 'window.parent.mahjongInteractiveStep' in viewer_js
