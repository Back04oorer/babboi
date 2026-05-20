from __future__ import annotations

import argparse
import asyncio
import inspect
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from riichienv import Observation

from .selfplay import (
    GREEDY_AGENT_ID,
    MORTAL_AGENT_ID,
    RANDOM_AGENT_ID,
    SelfPlayService,
    _mask_mjai_event_for_player,
)
from .state import VisibleState
from .utils import LOGGER, configure_logging


DEFAULT_RIICHILAB_URL = "wss://game.riichi.dev/ws/validate"
RIICHILAB_RANKED_URL = "wss://game.riichi.dev/ws/ranked"
DEFAULT_RIICHILAB_MODE = "validate"
RIICHILAB_URL_BY_MODE = {
    "validate": DEFAULT_RIICHILAB_URL,
    "ranked": RIICHILAB_RANKED_URL,
}
DEFAULT_TOKEN_ENV = "RIICHILAB_TOKEN"
AGENT_ALIASES = {
    "random": RANDOM_AGENT_ID,
    "greedy": GREEDY_AGENT_ID,
    "mortal": MORTAL_AGENT_ID,
}

MJAI_EVENT_TYPES = {
    "start_game",
    "start_kyoku",
    "dora",
    "reach",
    "reach_accepted",
    "tsumo",
    "dahai",
    "chi",
    "pon",
    "daiminkan",
    "ankan",
    "kakan",
    "hora",
    "ryukyoku",
    "end_kyoku",
    "end_game",
    "none",
}


@dataclass
class RiichiLabStats:
    received_messages: int = 0
    ingested_events: int = 0
    sent_actions: int = 0
    visible_state_failures: int = 0
    fallback_actions: int = 0

    def add(self, other: "RiichiLabStats") -> None:
        self.received_messages += other.received_messages
        self.ingested_events += other.ingested_events
        self.sent_actions += other.sent_actions
        self.visible_state_failures += other.visible_state_failures
        self.fallback_actions += other.fallback_actions


def _parse_json_message(raw_message: str | bytes) -> dict[str, Any]:
    if isinstance(raw_message, bytes):
        raw_message = raw_message.decode("utf-8")
    payload = json.loads(raw_message)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object from RiichiLab, got: {payload!r}")
    return payload


def _observation_events(obs: Observation) -> list[dict[str, Any]]:
    try:
        raw_events = obs.new_events()
    except Exception:
        return []

    events: list[dict[str, Any]] = []
    for raw_event in raw_events:
        if isinstance(raw_event, str):
            event = json.loads(raw_event)
        else:
            event = raw_event
        if isinstance(event, dict) and event.get("type") in MJAI_EVENT_TYPES:
            events.append(event)
    return events


def _action_to_wire_text(action) -> str:
    payload = action.to_mjai()
    if isinstance(payload, str):
        return payload
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def _resolve_token(token_env: str, token_file: str | None) -> str:
    if token_file:
        token = Path(token_file).expanduser().read_text(encoding="utf-8").strip()
    else:
        token = os.getenv(token_env, "").strip()
    if not token:
        source = f"--token-file {token_file}" if token_file else f"${token_env}"
        raise RuntimeError(f"RiichiLab token is empty. Set {source} before connecting.")
    return token


def resolve_riichilab_url(mode: str, url_override: str | None = None) -> str:
    if url_override:
        return url_override
    try:
        return RIICHILAB_URL_BY_MODE[mode]
    except KeyError as exc:
        choices = ", ".join(sorted(RIICHILAB_URL_BY_MODE))
        raise ValueError(f"Unsupported RiichiLab mode: {mode}. Expected one of: {choices}") from exc


def normalize_agent_spec(service: SelfPlayService, value: str) -> str:
    normalized = AGENT_ALIASES.get(value, value)
    valid_options = {option["value"] for option in service.checkpoint_options()}
    if normalized in valid_options:
        return normalized

    candidate = Path(normalized).expanduser()
    if not candidate.is_absolute():
        candidate = service.repo_root / candidate
    if candidate.exists() and candidate.suffix == ".pt":
        if candidate.is_relative_to(service.repo_root):
            return candidate.relative_to(service.repo_root).as_posix()
        return str(candidate)

    choices = ", ".join(sorted(AGENT_ALIASES))
    raise ValueError(f"Unsupported agent spec: {value}. Use {choices}, mortal, or a .pt checkpoint path.")


class RiichiLabClient:
    def __init__(
        self,
        service: SelfPlayService,
        agent_id: str,
        url: str = DEFAULT_RIICHILAB_URL,
        seed: int | None = None,
        player_id: int | None = None,
    ) -> None:
        self.service = service
        self.agent_id = agent_id
        self.url = url
        self.seed = int(time.time() * 1000) % (2**31 - 1) if seed is None else seed
        self.player_id: int | None = None
        self.visible_state: VisibleState | None = None
        self.agent = None
        self.pending_mjai_events: list[dict[str, Any]] = []
        self.stats = RiichiLabStats()

        if player_id is not None:
            self.set_player_id(player_id)

    def set_player_id(self, player_id: int) -> None:
        if player_id < 0 or player_id > 3:
            raise ValueError(f"RiichiLab player id must be in [0, 3], got {player_id}")
        if self.player_id == player_id and self.agent is not None and self.visible_state is not None:
            return

        self.close()
        self.player_id = player_id
        self.visible_state = VisibleState(player_id=player_id)
        self.agent = self.service._create_agent(self.agent_id, seat_index=player_id, seed=self.seed)

        remasked_events: list[dict[str, Any]] = []
        old_pending = self.pending_mjai_events
        self.pending_mjai_events = []
        for event in old_pending:
            masked = self._event_for_player(event)
            remasked_events.append(masked)
            self._apply_visible_event(masked)
        self.pending_mjai_events = remasked_events
        LOGGER.info("RiichiLab seat assigned: %s", player_id)

    def close(self) -> None:
        if self.agent is None:
            return
        close_method = getattr(self.agent, "close", None)
        if callable(close_method):
            close_method()
        self.agent = None

    def _event_for_player(self, event: dict[str, Any]) -> dict[str, Any]:
        if self.player_id is None:
            return dict(event)
        return _mask_mjai_event_for_player(event, self.player_id)

    def _apply_visible_event(self, event: dict[str, Any]) -> None:
        if self.visible_state is None:
            return
        try:
            self.visible_state.apply_event(event)
        except Exception as exc:
            LOGGER.warning("RiichiLab visible state disabled after event=%s error=%s", event, exc)
            self.visible_state = None
            self.stats.visible_state_failures += 1

    def ingest_game_event(self, event: dict[str, Any]) -> None:
        event_type = event.get("type")
        if event_type not in MJAI_EVENT_TYPES:
            return

        if event_type == "start_game" and event.get("id") is not None:
            self.set_player_id(int(event["id"]))

        masked = self._event_for_player(event)
        self.pending_mjai_events.append(masked)
        self._apply_visible_event(masked)
        self.stats.ingested_events += 1

    def _ensure_observation_events_ingested(self, obs: Observation) -> None:
        if self.pending_mjai_events and self.player_id is not None:
            return
        for event in _observation_events(obs):
            self.ingest_game_event(event)

    def choose_action_for_observation(self, obs: Observation) -> tuple[str, dict[str, Any]]:
        self._ensure_observation_events_ingested(obs)
        if self.player_id is None or self.agent is None:
            raise RuntimeError(
                "RiichiLab did not provide a player id yet. Wait for start_game or pass --player-id for debugging."
            )

        mjai_events = list(self.pending_mjai_events)
        self.pending_mjai_events.clear()
        action, meta = self.agent.choose_action(obs, self.visible_state, mjai_events=mjai_events)
        if meta.get("fallback"):
            self.stats.fallback_actions += 1
            LOGGER.warning("RiichiLab policy fallback: %s", meta)

        self.stats.sent_actions += 1
        return _action_to_wire_text(action), meta

    def handle_request_action(self, message: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        encoded_observation = message.get("observation")
        if not isinstance(encoded_observation, str) or not encoded_observation:
            raise ValueError(f"request_action is missing observation: {message}")
        obs = Observation.deserialize_from_base64(encoded_observation)
        return self.choose_action_for_observation(obs)

    def handle_server_message(self, message: dict[str, Any]) -> bool:
        self.stats.received_messages += 1
        message_type = message.get("type")
        if message_type == "request_action":
            return False
        if message_type in MJAI_EVENT_TYPES:
            self.ingest_game_event(message)
            return message_type == "end_game"
        if message_type in {"error", "fatal"}:
            raise RuntimeError(f"RiichiLab server error: {message}")
        LOGGER.debug("Ignoring RiichiLab message: %s", message)
        return False

    async def run_once(self, token: str) -> RiichiLabStats:
        import websockets

        headers = {"Authorization": f"Bearer {token}"}
        connect_kwargs: dict[str, Any] = {
            "ping_interval": 20,
            "ping_timeout": 20,
        }
        connect_params = inspect.signature(websockets.connect).parameters
        if "additional_headers" in connect_params:
            connect_kwargs["additional_headers"] = headers
        else:
            connect_kwargs["extra_headers"] = headers

        LOGGER.info("Connecting to RiichiLab: %s", self.url)
        async with websockets.connect(self.url, **connect_kwargs) as ws:
            async for raw_message in ws:
                message = _parse_json_message(raw_message)
                if message.get("type") == "request_action":
                    response_text, meta = self.handle_request_action(message)
                    await ws.send(response_text)
                    LOGGER.info("Sent RiichiLab action: %s meta=%s", response_text, meta)
                    continue
                if self.handle_server_message(message):
                    LOGGER.info("RiichiLab game ended")
                    break
        return self.stats


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Connect an existing Majiang policy to RiichiLab / riichi.dev")
    parser.add_argument(
        "--agent",
        default=os.getenv("MAJIANG_RIICHILAB_AGENT"),
        help="Policy spec: random, greedy, mortal, or a .pt checkpoint path",
    )
    parser.add_argument(
        "--mode",
        choices=sorted(RIICHILAB_URL_BY_MODE),
        default=os.getenv("RIICHILAB_MODE", DEFAULT_RIICHILAB_MODE),
        help="RiichiLab endpoint mode. validate runs the activation test; ranked joins the rating queue.",
    )
    parser.add_argument("--url", default=os.getenv("RIICHILAB_URL"), help="Explicit WebSocket URL override")
    parser.add_argument("--token-env", default=DEFAULT_TOKEN_ENV, help="Environment variable that contains the RiichiLab bot token")
    parser.add_argument("--token-file", default=None, help="Optional file containing the RiichiLab bot token")
    parser.add_argument("--repo-root", default=Path(__file__).resolve().parents[1])
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--games", type=int, default=1, help="Number of completed RiichiLab sessions to play before exiting")
    parser.add_argument("--player-id", type=int, choices=range(4), default=None, help="Debug fallback if start_game does not include an id")
    parser.add_argument("--log-level", default="INFO")
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    configure_logging(args.log_level)

    if not args.agent:
        parser.error("--agent or MAJIANG_RIICHILAB_AGENT is required")

    repo_root = Path(args.repo_root).expanduser().resolve()
    service = SelfPlayService(repo_root=repo_root, device=args.device)
    agent_id = normalize_agent_spec(service, args.agent)
    url = resolve_riichilab_url(args.mode, args.url)
    token = _resolve_token(args.token_env, args.token_file)

    if args.games < 1:
        parser.error("--games must be >= 1")

    total_stats = RiichiLabStats()
    for game_index in range(args.games):
        seed = None if args.seed is None else args.seed + game_index
        client = RiichiLabClient(
            service=service,
            agent_id=agent_id,
            url=url,
            seed=seed,
            player_id=args.player_id,
        )
        try:
            LOGGER.info("Starting RiichiLab session %s/%s", game_index + 1, args.games)
            stats = asyncio.run(client.run_once(token))
            total_stats.add(stats)
            LOGGER.info("RiichiLab session %s/%s stats: %s", game_index + 1, args.games, stats)
        finally:
            client.close()
    LOGGER.info("RiichiLab total stats after %s session(s): %s", args.games, total_stats)


if __name__ == "__main__":
    main()
