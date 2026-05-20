from __future__ import annotations

import json
from pathlib import Path

from riichienv import RiichiEnv

from src.riichilab_client import RIICHILAB_RANKED_URL, RiichiLabClient, RiichiLabStats, normalize_agent_spec, resolve_riichilab_url
from src.selfplay import GREEDY_AGENT_ID, RANDOM_AGENT_ID, SelfPlayService, _match_external_payload_to_legal_action


def test_normalize_riichilab_agent_aliases():
    repo_root = Path(__file__).resolve().parents[1]
    service = SelfPlayService(repo_root=repo_root, device="cpu")

    assert normalize_agent_spec(service, "random") == RANDOM_AGENT_ID
    assert normalize_agent_spec(service, "greedy") == GREEDY_AGENT_ID


def test_riichilab_ranked_mode_resolves_ranked_url():
    assert resolve_riichilab_url("ranked") == RIICHILAB_RANKED_URL
    assert resolve_riichilab_url("ranked", "wss://example.test/ws/custom") == "wss://example.test/ws/custom"


def test_riichilab_stats_add_accumulates_sessions():
    stats = RiichiLabStats(received_messages=1, ingested_events=2, sent_actions=3, visible_state_failures=4, fallback_actions=5)
    stats.add(RiichiLabStats(received_messages=10, ingested_events=20, sent_actions=30, visible_state_failures=40, fallback_actions=50))

    assert stats == RiichiLabStats(
        received_messages=11,
        ingested_events=22,
        sent_actions=33,
        visible_state_failures=44,
        fallback_actions=55,
    )


def test_riichilab_client_reuses_existing_policy_with_visible_state():
    repo_root = Path(__file__).resolve().parents[1]
    service = SelfPlayService(repo_root=repo_root, device="cpu")
    client = RiichiLabClient(service=service, agent_id=GREEDY_AGENT_ID, player_id=0, seed=0)

    env = RiichiEnv(seed=0)
    obs_map = env.reset(seed=0)
    for event in env.mjai_log:
        client.ingest_game_event(event)

    try:
        response_text, meta = client.choose_action_for_observation(obs_map[0])
    finally:
        client.close()

    response_payload = json.loads(response_text)
    assert meta["policy"] == GREEDY_AGENT_ID
    assert _match_external_payload_to_legal_action(response_payload, obs_map[0].legal_actions()) is not None
    assert client.pending_mjai_events == []
    assert client.stats.sent_actions == 1


def test_riichilab_client_can_bootstrap_events_from_observation():
    repo_root = Path(__file__).resolve().parents[1]
    service = SelfPlayService(repo_root=repo_root, device="cpu")
    client = RiichiLabClient(service=service, agent_id=RANDOM_AGENT_ID, player_id=0, seed=0)

    env = RiichiEnv(seed=1)
    obs = env.reset(seed=1)[0]

    try:
        response_text, _meta = client.choose_action_for_observation(obs)
    finally:
        client.close()

    response_payload = json.loads(response_text)
    assert _match_external_payload_to_legal_action(response_payload, obs.legal_actions()) is not None
    assert client.stats.ingested_events > 0
