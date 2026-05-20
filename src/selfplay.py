from __future__ import annotations

import base64
import gzip
import hashlib
import json
import os
import random
import select
import shlex
import subprocess
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from riichienv import ActionType, RiichiEnv, calculate_shanten, convert as cvt
from riichienv.game_mode import GameType
from riichienv.visualizer import viewer as riichienv_viewer
from riichienv.visualizer.viewer import GameViewer

from .actions import ACTION_TYPE_TO_INDEX, CALL_DETAIL_TO_INDEX
from .features import FEATURE_SPEC, encode_model_inputs
from .model import build_policy_network, PolicyNetwork
from .state import VisibleState
from .utils import LOGGER, TILE34, tile_to_34, tile_to_encoding

RANDOM_AGENT_ID = "__random__"
GREEDY_AGENT_ID = "__greedy_efficiency__"
MORTAL_AGENT_ID = "__mortal__"
HUMAN_AGENT_ID = "__human__"
SEAT_NAMES = ["East", "South", "West", "North"]
SEAT_LABELS_ZH = ["东家", "南家", "西家", "北家"]
GAME_MODE_BY_NAME = {
    "ikkyoku": GameType.YON_IKKYOKU,
    "tonpu": GameType.YON_TONPUSEN,
    "hanchan": GameType.YON_HANCHAN,
}
DEFAULT_GAME_MODE_NAME = "ikkyoku"
SUPPORTED_CHECKPOINT_SUFFIXES = {".pt"}

_VIEWER_JS_ORIGINAL_LOADER = riichienv_viewer._get_viewer_js_compressed_base64
_VIEWER_JS_PATCHED_CACHE: tuple[str, str] | None = None


def _patch_viewer_js_for_masked_hands(js_code: str) -> str:
    replacements = {
        'let t=this.current.players[e.actor],r=this.current.conditions,o=t.hand.indexOf(e.pai);o>=0&&t.hand.splice(o,1),t.hand=He(t.hand)':
            'let t=this.current.players[e.actor],r=this.current.conditions,o=t.hand.indexOf(e.pai);o<0&&(o=t.hand.indexOf("?"));o>=0&&t.hand.splice(o,1),t.hand=He(t.hand)',
        'e.consumed.forEach(s=>{let n=t.hand.indexOf(s);n>=0&&t.hand.splice(n,1)}),t.melds.push':
            'e.consumed.forEach(s=>{let n=t.hand.indexOf(s);n<0&&(n=t.hand.indexOf("?"));n>=0&&t.hand.splice(n,1)}),t.melds.push',
        'e.consumed.forEach(o=>{let s=t.hand.indexOf(o);s>=0&&t.hand.splice(s,1)}),t.melds.push':
            'e.consumed.forEach(o=>{let s=t.hand.indexOf(o);s<0&&(s=t.hand.indexOf("?"));s>=0&&t.hand.splice(s,1)}),t.melds.push',
        'let t=this.current.players[e.actor],r=e.pai,o=t.hand.indexOf(r);o>=0&&t.hand.splice(o,1);let s=k=>':
            'let t=this.current.players[e.actor],r=e.pai,o=t.hand.indexOf(r);o<0&&(o=t.hand.indexOf("?"));o>=0&&t.hand.splice(o,1);let s=k=>',
        'let r=t.hand.indexOf("N");r>=0?t.hand.splice(r,1):console.warn':
            'let r=t.hand.indexOf("N");r<0&&(r=t.hand.indexOf("?"));r>=0?t.hand.splice(r,1):console.warn',
        'stepForward(){this.isThrottled()||this.viewer.gameState.stepForward()&&(this.viewer.update(),this.notifyPositionChange())}':
            'stepForward(){if(this.isThrottled())return;if(this.viewer.gameState.stepForward())this.viewer.update(),this.notifyPositionChange();else try{let e=window.parent&&window.parent.mahjongInteractiveStep;typeof e=="function"&&e()}catch(e){}}',
    }
    patched = js_code
    for old, new in replacements.items():
        if old not in patched:
            LOGGER.warning("Masked-hand viewer JS patch target not found: %s", old[:80])
            continue
        patched = patched.replace(old, new, 1)
    return patched


def _get_masked_hand_aware_viewer_js_compressed_base64() -> tuple[str, str]:
    global _VIEWER_JS_PATCHED_CACHE
    if _VIEWER_JS_PATCHED_CACHE is not None:
        return _VIEWER_JS_PATCHED_CACHE
    compressed_b64, _viewer_hash = _VIEWER_JS_ORIGINAL_LOADER()
    if not compressed_b64:
        return compressed_b64, _viewer_hash
    js_code = gzip.decompress(base64.b64decode(compressed_b64)).decode("utf-8")
    patched_js = _patch_viewer_js_for_masked_hands(js_code)
    patched_compressed = gzip.compress(patched_js.encode("utf-8"))
    patched_b64 = base64.b64encode(patched_compressed).decode("utf-8")
    patched_hash = hashlib.md5(patched_compressed).hexdigest()
    _VIEWER_JS_PATCHED_CACHE = (patched_b64, patched_hash)
    return _VIEWER_JS_PATCHED_CACHE


riichienv_viewer._get_viewer_js_compressed_base64 = _get_masked_hand_aware_viewer_js_compressed_base64


def normalize_game_mode(game_mode: str | GameType | None, default: str = DEFAULT_GAME_MODE_NAME) -> GameType:
    if isinstance(game_mode, GameType):
        return game_mode
    mode_name = default if game_mode in (None, "") else game_mode
    if not isinstance(mode_name, str) or mode_name not in GAME_MODE_BY_NAME:
        choices = ", ".join(sorted(GAME_MODE_BY_NAME))
        raise ValueError(f"Unsupported game mode: {game_mode}. Expected one of: {choices}")
    return GAME_MODE_BY_NAME[mode_name]


def game_mode_name(game_mode: GameType) -> str:
    for name, candidate in GAME_MODE_BY_NAME.items():
        if candidate == game_mode:
            return name
    return game_mode.name


@dataclass(frozen=True)
class ExternalMjaiAgentSpec:
    agent_id: str
    label: str
    command_template: str
    timeout_sec: float = 5.0
    cwd: Path | None = None


@dataclass(frozen=True)
class ActionSignature:
    action_type: int
    discard_tile: int | None = None
    call_detail: int | None = None


@dataclass
class SimulationRecord:
    simulation_id: str
    seed: int
    players: list[str]
    game_mode: str
    final_scores: list[int]
    final_ranks: list[int]
    rounds: list[dict[str, Any]]
    step_count: int
    event_count: int
    visible_state_failures: list[int]
    unsupported_action_fallbacks: int
    random_action_fallbacks: int
    viewer_html: str
    mjai_log: list[dict[str, Any]]
    created_at: float
    perspective: int | None = None

    def to_summary(self) -> dict[str, Any]:
        return {
            "simulation_id": self.simulation_id,
            "seed": self.seed,
            "players": self.players,
            "game_mode": self.game_mode,
            "final_scores": self.final_scores,
            "final_ranks": self.final_ranks,
            "rounds": self.rounds,
            "step_count": self.step_count,
            "event_count": self.event_count,
            "visible_state_failures": self.visible_state_failures,
            "unsupported_action_fallbacks": self.unsupported_action_fallbacks,
            "random_action_fallbacks": self.random_action_fallbacks,
            "created_at": self.created_at,
            "perspective": self.perspective,
        }


class SimulationStore:
    def __init__(self, capacity: int = 8) -> None:
        self.capacity = max(1, capacity)
        self._items: OrderedDict[str, SimulationRecord] = OrderedDict()

    def add(self, record: SimulationRecord) -> None:
        if record.simulation_id in self._items:
            self._items.pop(record.simulation_id)
        self._items[record.simulation_id] = record
        while len(self._items) > self.capacity:
            self._items.popitem(last=False)

    def get(self, simulation_id: str) -> SimulationRecord | None:
        record = self._items.get(simulation_id)
        if record is None:
            return None
        self._items.move_to_end(simulation_id)
        return record


class InteractiveMatchStore:
    def __init__(self, capacity: int = 4) -> None:
        self.capacity = max(1, capacity)
        self._items: OrderedDict[str, InteractiveMatch] = OrderedDict()

    def add(self, match: InteractiveMatch) -> None:
        if match.match_id in self._items:
            self._items.pop(match.match_id)
        self._items[match.match_id] = match
        while len(self._items) > self.capacity:
            _, stale = self._items.popitem(last=False)
            stale.close()

    def get(self, match_id: str) -> InteractiveMatch | None:
        match = self._items.get(match_id)
        if match is None:
            return None
        self._items.move_to_end(match_id)
        return match


class RandomPolicy:
    def __init__(self, seed: int) -> None:
        self._rng = random.Random(seed)

    def close(self) -> None:
        return None

    def choose_action(self, obs, visible_state: VisibleState | None, mjai_events: list[dict[str, Any]] | None = None):
        legal_actions = obs.legal_actions()
        action = self._rng.choice(legal_actions)
        return action, {"policy": RANDOM_AGENT_ID, "fallback": "random_agent"}


class CheckpointPolicy:
    def __init__(self, checkpoint_path: Path, model: PolicyNetwork, device: torch.device) -> None:
        self.checkpoint_path = checkpoint_path
        self.model = model
        self.device = device

    def close(self) -> None:
        return None

    def choose_action(self, obs, visible_state: VisibleState | None, mjai_events: list[dict[str, Any]] | None = None):
        legal_actions = obs.legal_actions()
        if visible_state is None:
            return random.choice(legal_actions), {
                "policy": str(self.checkpoint_path),
                "fallback": "visible_state_unavailable",
            }

        model_inputs_np = encode_model_inputs(visible_state)
        model_inputs = {}
        for key, value in model_inputs_np.items():
            tensor = torch.from_numpy(value).unsqueeze(0).to(self.device)
            if key == "features":
                tensor = tensor.float()
            model_inputs[key] = tensor
        with torch.inference_mode():
            logits = self.model(model_inputs)
        action_logits = logits["action_type"][0].detach().cpu()
        discard_logits = logits["discard"][0].detach().cpu()
        call_logits = logits["call_detail"][0].detach().cpu()

        best_action = None
        best_signature = None
        best_score = float("-inf")
        unsupported = 0

        for action in legal_actions:
            signature = _action_signature(action)
            if signature is None:
                unsupported += 1
                continue
            score = float(action_logits[signature.action_type].item())
            if signature.discard_tile is not None:
                score += float(discard_logits[signature.discard_tile].item())
            if signature.call_detail is not None:
                score += float(call_logits[signature.call_detail].item())
            if best_action is None or score > best_score:
                best_action = action
                best_signature = signature
                best_score = score

        if best_action is None:
            return random.choice(legal_actions), {
                "policy": str(self.checkpoint_path),
                "fallback": "unsupported_legal_actions",
                "unsupported_action_count": unsupported,
            }

        meta = {
            "policy": str(self.checkpoint_path),
            "score": best_score,
            "fallback": None,
            "action_type": best_signature.action_type if best_signature is not None else None,
            "discard_tile": best_signature.discard_tile if best_signature is not None else None,
            "call_detail": best_signature.call_detail if best_signature is not None else None,
            "unsupported_action_count": unsupported,
        }
        return best_action, meta


def _canonical_action_or_none(legal_actions, action_type: ActionType):
    for action in legal_actions:
        if action.action_type == action_type:
            return action
    return None


def _counts_to_mjai_tiles(hand_counts, hand_red_counts) -> list[str]:
    tiles: list[str] = []
    red_lookup = {4: 0, 13: 1, 22: 2}
    for tile34, count_value in enumerate(hand_counts.tolist()):
        count = int(count_value)
        if count <= 0:
            continue
        base = TILE34[tile34]
        red_count = 0
        red_offset = red_lookup.get(tile34)
        if red_offset is not None:
            red_count = min(int(hand_red_counts[red_offset]), count)
        if red_count:
            tiles.extend([f"{base}r"] * red_count)
        if count > red_count:
            tiles.extend([base] * (count - red_count))
    return tiles


def _shanten_from_counts(hand_counts, hand_red_counts) -> int:
    hand_tiles = _counts_to_mjai_tiles(hand_counts, hand_red_counts)
    return int(calculate_shanten(cvt.mjai_to_tid_list(hand_tiles)))


def _tile_keep_value(hand_counts, tile34: int) -> int:
    count = int(hand_counts[tile34])
    suit = tile34 // 9
    rank = tile34 % 9
    value = 0

    if suit >= 3:
        if count >= 2:
            value += 8 + count
        else:
            value -= 3
        return value

    if count >= 2:
        value += 6 + count

    for delta, weight in ((-2, 1), (-1, 3), (1, 3), (2, 1)):
        other_rank = rank + delta
        if 0 <= other_rank < 9:
            other_tile = suit * 9 + other_rank
            value += int(hand_counts[other_tile]) * weight

    if 1 <= rank <= 7:
        value += 1
    if 3 <= rank <= 5:
        value += 1
    return value


def _remaining_draw_count(visible_state: VisibleState, post_hand_counts, discarded_tile34: int, draw_tile34: int) -> int:
    visible_public = int(visible_state.discard_matrix[:, draw_tile34].sum() + visible_state.meld_matrix[:, draw_tile34].sum())
    visible_dora_markers = int(visible_state.dora_counts[draw_tile34])
    in_post_hand = int(post_hand_counts[draw_tile34])
    discarded_now = 1 if draw_tile34 == discarded_tile34 else 0
    return max(0, 4 - visible_public - visible_dora_markers - in_post_hand - discarded_now)


def _evaluate_discard_action(visible_state: VisibleState, action) -> tuple[tuple, dict[str, Any]] | None:
    payload = _action_payload(action)
    discard_tile = payload.get("pai")
    if discard_tile is None and getattr(action, "tile", 0):
        discard_tile = cvt.tid_to_mjai(int(action.tile))
    if discard_tile is None:
        return None

    encoding = tile_to_encoding(discard_tile)
    tile34 = encoding.tile34
    if visible_state.hand_counts[tile34] <= 0:
        return None
    if encoding.is_red and encoding.red_offset is not None and visible_state.hand_red_counts[encoding.red_offset] <= 0:
        return None

    post_hand_counts = visible_state.hand_counts.copy()
    post_hand_red_counts = visible_state.hand_red_counts.copy()
    post_hand_counts[tile34] -= 1
    if encoding.is_red and encoding.red_offset is not None:
        post_hand_red_counts[encoding.red_offset] -= 1

    shanten = _shanten_from_counts(post_hand_counts, post_hand_red_counts)
    ukeire = 0
    effective_kinds = 0

    for draw_tile34 in range(34):
        remaining = _remaining_draw_count(visible_state, post_hand_counts, tile34, draw_tile34)
        if remaining <= 0:
            continue
        draw_counts = post_hand_counts.copy()
        draw_counts[draw_tile34] += 1
        if _shanten_from_counts(draw_counts, post_hand_red_counts) < shanten:
            ukeire += remaining
            effective_kinds += 1

    riichi_bonus = 1 if action.action_type == ActionType.RIICHI else 0
    score = (
        -shanten,
        ukeire,
        effective_kinds,
        riichi_bonus,
        -_tile_keep_value(visible_state.hand_counts, tile34),
        0 if not encoding.is_red else -1,
        -tile34,
    )
    meta = {
        "discard_tile": discard_tile,
        "shanten": shanten,
        "ukeire": ukeire,
        "effective_kinds": effective_kinds,
        "riichi": bool(riichi_bonus),
    }
    return score, meta


class GreedyEfficiencyPolicy:
    def __init__(self, seed: int) -> None:
        self._rng = random.Random(seed)

    def close(self) -> None:
        return None

    def choose_action(self, obs, visible_state: VisibleState | None, mjai_events: list[dict[str, Any]] | None = None):
        legal_actions = obs.legal_actions()

        win_action = _canonical_action_or_none(legal_actions, ActionType.TSUMO)
        if win_action is not None:
            return win_action, {"policy": GREEDY_AGENT_ID, "fallback": None, "reason": "tsumo"}

        win_action = _canonical_action_or_none(legal_actions, ActionType.RON)
        if win_action is not None:
            return win_action, {"policy": GREEDY_AGENT_ID, "fallback": None, "reason": "ron"}

        if visible_state is None:
            action = self._rng.choice(legal_actions)
            return action, {"policy": GREEDY_AGENT_ID, "fallback": "visible_state_unavailable"}

        best_action = None
        best_score = None
        best_meta = None
        for action in legal_actions:
            if action.action_type not in {ActionType.DISCARD, ActionType.RIICHI}:
                continue
            evaluated = _evaluate_discard_action(visible_state, action)
            if evaluated is None:
                continue
            score, meta = evaluated
            if best_score is None or score > best_score:
                best_action = action
                best_score = score
                best_meta = meta

        if best_action is not None:
            return best_action, {"policy": GREEDY_AGENT_ID, "fallback": None, **best_meta}

        pass_action = _canonical_action_or_none(legal_actions, ActionType.PASS)
        if pass_action is not None:
            return pass_action, {"policy": GREEDY_AGENT_ID, "fallback": None, "reason": "pass_calls"}

        action = self._rng.choice(legal_actions)
        return action, {"policy": GREEDY_AGENT_ID, "fallback": "random_no_discard_path"}


def _action_payload(action) -> dict[str, Any]:
    payload = action.to_mjai()
    if isinstance(payload, str):
        return json.loads(payload)
    return payload


def _action_signature(action) -> ActionSignature | None:
    payload = _action_payload(action)
    action_type = action.action_type
    if action_type == ActionType.DISCARD:
        return ActionSignature(
            action_type=ACTION_TYPE_TO_INDEX["discard"],
            discard_tile=tile_to_34(payload["pai"]),
        )
    if action_type == ActionType.RIICHI:
        discard_tile = None
        pai = payload.get("pai")
        if pai is None and getattr(action, "tile", 0):
            pai = cvt.tid_to_mjai(int(action.tile))
        if pai is not None:
            discard_tile = tile_to_34(pai)
        return ActionSignature(
            action_type=ACTION_TYPE_TO_INDEX["riichi"],
            discard_tile=discard_tile,
        )
    if action_type == ActionType.CHI:
        return ActionSignature(
            action_type=ACTION_TYPE_TO_INDEX["chi"],
            call_detail=CALL_DETAIL_TO_INDEX["chi"],
        )
    if action_type == ActionType.PON:
        return ActionSignature(
            action_type=ACTION_TYPE_TO_INDEX["pon"],
            call_detail=CALL_DETAIL_TO_INDEX["pon"],
        )
    if action_type == ActionType.DAIMINKAN:
        return ActionSignature(
            action_type=ACTION_TYPE_TO_INDEX["kan"],
            call_detail=CALL_DETAIL_TO_INDEX["daiminkan"],
        )
    if action_type == ActionType.KAKAN:
        return ActionSignature(
            action_type=ACTION_TYPE_TO_INDEX["kan"],
            call_detail=CALL_DETAIL_TO_INDEX["kakan"],
        )
    if action_type == ActionType.ANKAN:
        return ActionSignature(
            action_type=ACTION_TYPE_TO_INDEX["kan"],
            call_detail=CALL_DETAIL_TO_INDEX["ankan"],
        )
    if action_type == ActionType.RON:
        return ActionSignature(action_type=ACTION_TYPE_TO_INDEX["ron"])
    if action_type == ActionType.TSUMO:
        return ActionSignature(action_type=ACTION_TYPE_TO_INDEX["tsumo"])
    if action_type == ActionType.PASS:
        return ActionSignature(action_type=ACTION_TYPE_TO_INDEX["pass"])
    return None


def _strip_mjai_meta(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _strip_mjai_meta(subvalue) for key, subvalue in value.items() if key != "meta"}
    if isinstance(value, list):
        return [_strip_mjai_meta(item) for item in value]
    return value


def _payload_fingerprint(payload: dict[str, Any]) -> str:
    canonical = _strip_mjai_meta(payload)
    return json.dumps(canonical, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _payload_matches_legal_payload(payload: dict[str, Any], legal_payload: dict[str, Any]) -> bool:
    if payload.get("type") != legal_payload.get("type"):
        return False

    for key, value in legal_payload.items():
        if key == "actor" and key not in payload and legal_payload.get("type") == "ryukyoku":
            continue
        if key == "pai" and key not in payload and legal_payload.get("type") == "ankan":
            consumed = payload.get("consumed")
            if isinstance(consumed, list) and consumed:
                normalized_value = tile_to_34(value)
                if all(tile_to_34(tile) == normalized_value for tile in consumed):
                    continue
        if key not in payload or payload.get(key) != value:
            return False
    return True


def _match_external_payload_to_legal_action(payload: dict[str, Any], legal_actions):
    if not isinstance(payload, dict) or "type" not in payload:
        raise ValueError(f"Expected MJAI action object, got: {payload!r}")

    target_fingerprint = _payload_fingerprint(payload)
    for action in legal_actions:
        if _payload_fingerprint(_action_payload(action)) == target_fingerprint:
            return action

    # Some external MJAI bots include extra fields such as target/meta while
    # the riichienv legal action payload only contains the canonical subset.
    # Accept the response when every canonical legal-action field matches.
    for action in legal_actions:
        legal_payload = _action_payload(action)
        if _payload_matches_legal_payload(payload, legal_payload):
            return action

    action_type = payload.get("type")
    if action_type == "none":
        pass_action = _canonical_action_or_none(legal_actions, ActionType.PASS)
        if pass_action is not None:
            return pass_action

    if action_type == "dahai":
        pai = payload.get("pai")
        tsumogiri = payload.get("tsumogiri")
        matches = []
        for action in legal_actions:
            if action.action_type != ActionType.DISCARD:
                continue
            action_payload = _action_payload(action)
            if pai is not None and action_payload.get("pai") != pai:
                continue
            if tsumogiri is not None and "tsumogiri" in action_payload and action_payload.get("tsumogiri") != tsumogiri:
                continue
            matches.append(action)
        if matches:
            return matches[0]

    if action_type == "reach":
        pai = payload.get("pai")
        matches = []
        for action in legal_actions:
            if action.action_type != ActionType.RIICHI:
                continue
            action_payload = _action_payload(action)
            action_pai = action_payload.get("pai")
            if pai is not None and action_pai is not None and action_pai != pai:
                continue
            matches.append(action)
        if len(matches) == 1:
            return matches[0]

    return None


def _mask_mjai_event_for_player(event: dict[str, Any], player_id: int) -> dict[str, Any]:
    event_type = event.get("type")
    masked = dict(event)
    if event_type == "start_game":
        masked.setdefault("id", player_id)
        return masked
    if event_type == "start_kyoku":
        raw_tehais = event.get("tehais", [])
        masked_tehais = []
        for seat, hand in enumerate(raw_tehais):
            hand_list = list(hand)
            if seat != player_id:
                hand_list = ["?"] * len(hand_list)
            masked_tehais.append(hand_list)
        masked["tehais"] = masked_tehais
        return masked
    if event_type == "tsumo" and int(event.get("actor", -1)) != player_id:
        masked["pai"] = "?"
    return masked


def _masked_log_for_player(mjai_log: list[dict[str, Any]], player_id: int) -> list[dict[str, Any]]:
    return [_mask_mjai_event_for_player(event, player_id) for event in mjai_log]


def _viewer_html_from_masked_log(
    mjai_log: list[dict[str, Any]],
    player_id: int,
    step: int | None = None,
    freeze: bool = True,
) -> str:
    masked_log = _masked_log_for_player(mjai_log, player_id)
    viewer = GameViewer.from_list(masked_log)
    # MetadataInjector cannot parse hidden "?" tiles. The frontend viewer can render
    # masked MJAI directly, so skip enrichment to avoid leaking full hands or logging tracebacks.
    viewer._enriched_log = masked_log
    viewer._round_win_results = []
    viewer_html = viewer.show(step=step, perspective=player_id, freeze=freeze).data
    return viewer_html.replace(
        "new window.RiichiEnv3DViewer(",
        "window.__mahjongViewer = new window.RiichiEnv3DViewer(",
        1,
    )


class ExternalMjaiPolicy:
    def __init__(self, spec: ExternalMjaiAgentSpec, seat_index: int) -> None:
        self.spec = spec
        self.seat_index = seat_index
        self.process: subprocess.Popen[str] | None = None

    def _render_command(self) -> list[str]:
        command_template = self.spec.command_template
        if "{seat}" in command_template:
            rendered = command_template.format(seat=self.seat_index)
        else:
            rendered = f"{command_template} {self.seat_index}"
        return shlex.split(rendered)

    def _consume_stderr_tail(self) -> str:
        if self.process is None or self.process.stderr is None:
            return ""
        try:
            stderr_output = self.process.stderr.read()
        except Exception:
            return ""
        return stderr_output.strip()

    def _ensure_process(self) -> None:
        if self.process is not None:
            if self.process.poll() is None:
                return
            stderr_tail = self._consume_stderr_tail()
            raise RuntimeError(
                f"External MJAI agent '{self.spec.label}' exited early with code {self.process.returncode}: {stderr_tail}"
            )

        self.process = subprocess.Popen(
            self._render_command(),
            cwd=str(self.spec.cwd) if self.spec.cwd is not None else None,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )

    def _read_response_line(self) -> str:
        if self.process is None or self.process.stdout is None:
            raise RuntimeError(f"External MJAI agent '{self.spec.label}' is not running")

        ready, _, _ = select.select([self.process.stdout], [], [], self.spec.timeout_sec)
        if not ready:
            raise TimeoutError(
                f"External MJAI agent '{self.spec.label}' timed out after {self.spec.timeout_sec:.1f}s waiting for a response"
            )

        line = self.process.stdout.readline()
        if not line:
            stderr_tail = self._consume_stderr_tail()
            raise RuntimeError(
                f"External MJAI agent '{self.spec.label}' closed stdout unexpectedly: {stderr_tail}"
            )
        latest = line.strip()

        while True:
            ready, _, _ = select.select([self.process.stdout], [], [], 0.01)
            if not ready:
                break
            line = self.process.stdout.readline()
            if not line:
                break
            latest = line.strip()
        return latest

    def choose_action(self, obs, visible_state: VisibleState | None, mjai_events: list[dict[str, Any]] | None = None):
        self._ensure_process()
        legal_actions = obs.legal_actions()
        payload_batch = mjai_events or []
        if self.process is None or self.process.stdin is None:
            raise RuntimeError(f"External MJAI agent '{self.spec.label}' failed to start")

        try:
            for event in payload_batch:
                self.process.stdin.write(json.dumps(event, ensure_ascii=False) + "\n")
            self.process.stdin.flush()
        except BrokenPipeError as exc:
            stderr_tail = self._consume_stderr_tail()
            raise RuntimeError(
                f"External MJAI agent '{self.spec.label}' broke its stdin pipe: {stderr_tail}"
            ) from exc

        raw_response = self._read_response_line()
        try:
            response_payload = json.loads(raw_response)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"External MJAI agent '{self.spec.label}' returned invalid JSON: {raw_response}"
            ) from exc

        action = _match_external_payload_to_legal_action(response_payload, legal_actions)
        if action is None:
            legal_payloads = [_strip_mjai_meta(_action_payload(action)) for action in legal_actions]
            raise ValueError(
                f"External MJAI agent '{self.spec.label}' returned an illegal action: {response_payload}; legal={legal_payloads}"
            )

        return action, {
            "policy": self.spec.label,
            "fallback": None,
            "external_response": response_payload,
        }

    def close(self) -> None:
        if self.process is None:
            return
        try:
            if self.process.stdin is not None:
                self.process.stdin.close()
        except Exception:
            pass
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=2.0)
        self.process = None


def _tile_label_zh(tile: Any) -> str:
    if not isinstance(tile, str) or not tile:
        return "?"
    honors = {
        "E": "东",
        "S": "南",
        "W": "西",
        "N": "北",
        "P": "白",
        "F": "发",
        "C": "中",
    }
    if tile in honors:
        return honors[tile]
    red = tile.endswith("r")
    base = tile[:-1] if red else tile
    if len(base) != 2:
        return tile
    value, suit = base[0], base[1]
    suit_labels = {"m": "万", "p": "筒", "s": "索"}
    suit_label = suit_labels.get(suit)
    if suit_label is None:
        return tile
    prefix = "红" if red else ""
    return f"{prefix}{value}{suit_label}"


def _tiles_detail_zh(tiles: list[Any], pai: Any | None = None) -> str:
    parts = [_tile_label_zh(tile) for tile in tiles]
    if pai:
        called_tile = _tile_label_zh(pai)
        parts.append(f"+ {called_tile}" if parts else called_tile)
    return " ".join(parts)


def _human_action_label(payload: dict[str, Any]) -> str:
    action_type = payload.get("type", "action")
    if action_type == "dahai":
        suffix = "（摸切）" if payload.get("tsumogiri") else ""
        return f"打 {_tile_label_zh(payload.get('pai', '?'))}{suffix}"
    if action_type == "reach":
        pai = payload.get("pai")
        return f"立直 {_tile_label_zh(pai)}" if pai else "立直"
    if action_type == "none":
        return "过"
    if action_type in {"chi", "pon", "daiminkan", "ankan", "kakan"}:
        consumed = payload.get("consumed") or []
        pai = payload.get("pai")
        detail = _tiles_detail_zh(consumed, pai)
        label = {
            "chi": "吃",
            "pon": "碰",
            "daiminkan": "大明杠",
            "ankan": "暗杠",
            "kakan": "加杠",
        }[action_type]
        return f"{label} {detail}".strip()
    if action_type in {"hora", "ron"}:
        actor = payload.get("actor")
        target = payload.get("target")
        return "自摸" if actor is not None and target == actor else "荣和"
    if action_type == "tsumo":
        return "自摸"
    return str(action_type)


def _public_event_label(event: dict[str, Any]) -> str | None:
    actor = event.get("actor")
    actor_name = SEAT_LABELS_ZH[actor] if isinstance(actor, int) and 0 <= actor < len(SEAT_LABELS_ZH) else None
    event_type = event.get("type")

    if event_type == "dahai" and actor_name is not None:
        suffix = "（摸切）" if event.get("tsumogiri") else ""
        return f"{actor_name}: 打 {_tile_label_zh(event.get('pai', '?'))}{suffix}"
    if event_type == "reach" and actor_name is not None:
        return f"{actor_name}: 立直"
    if event_type in {"chi", "pon", "daiminkan", "ankan", "kakan"} and actor_name is not None:
        payload = _strip_mjai_meta(event)
        return f"{actor_name}: {_human_action_label(payload)}"
    if event_type == "hora" and actor_name is not None:
        target = event.get("target")
        win_type = "自摸" if target == actor else "荣和"
        return f"{actor_name}: {win_type} {_tile_label_zh(event.get('pai', ''))}".strip()
    if event_type in {"ryukyoku", "end_kyoku"}:
        return "本局结束"
    return None


def _recent_public_action_labels(mjai_log: list[dict[str, Any]], limit: int = 12) -> list[str]:
    labels = []
    for event in reversed(mjai_log):
        label = _public_event_label(event)
        if label is None:
            continue
        labels.append(label)
        if len(labels) >= limit:
            break
    labels.reverse()
    return labels


def _human_action_options(obs) -> list[dict[str, Any]]:
    options = []
    for index, action in enumerate(obs.legal_actions()):
        payload = _strip_mjai_meta(_action_payload(action))
        options.append(
            {
                "index": index,
                "label": _human_action_label(payload),
                "payload": payload,
            }
        )
    return options


class InteractiveMatch:
    def __init__(
        self,
        service: SelfPlayService,
        players: list[str],
        human_seat: int,
        seed: int,
        game_mode: GameType,
    ) -> None:
        self.service = service
        self.match_id = f"human-{int(time.time() * 1000)}"
        self.seed = seed
        self.players = players
        self.human_seat = human_seat
        self.game_mode = game_mode
        self.env = RiichiEnv(game_mode=game_mode, seed=seed)
        self.visible_states: list[VisibleState | None] = [VisibleState(player_id=i) for i in range(4)]
        self.visible_state_failures = [0, 0, 0, 0]
        self.unsupported_action_fallbacks = 0
        self.random_action_fallbacks = 0
        self.step_count = 0
        self.processed_log_len = 0
        self.agent_log_offsets = [0, 0, 0, 0]
        self.created_at = time.time()
        self.final_record: SimulationRecord | None = None
        self.viewer_step: int | None = None
        self.agents = []
        try:
            for seat_index, spec in enumerate(players):
                if seat_index == human_seat:
                    self.agents.append(None)
                else:
                    self.agents.append(service._create_agent(spec, seat_index=seat_index, seed=seed))
            self.obs_map = self.env.reset(seed=seed)
            self.processed_log_len = self.service._apply_new_events(
                self.env.mjai_log,
                self.processed_log_len,
                self.visible_states,
                self.visible_state_failures,
            )
            self._advance_until_human_or_done()
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        for agent in self.agents:
            close_method = getattr(agent, "close", None)
            if callable(close_method):
                close_method()

    def submit_human_action(self, action_index: int) -> dict[str, Any]:
        if self.env.done():
            return self.to_payload()
        if self.human_seat not in self.obs_map:
            raise ValueError("No human action is pending")

        legal_actions = list(self.obs_map[self.human_seat].legal_actions())
        if action_index < 0 or action_index >= len(legal_actions):
            raise ValueError(f"Illegal human action index: {action_index}")

        actions = {self.human_seat: legal_actions[action_index]}
        for player_id, obs in self.obs_map.items():
            if player_id == self.human_seat:
                continue
            actions[player_id] = self._choose_agent_action(player_id, obs)
        self._step(actions)
        action_viewer_step = max(0, len(self.env.mjai_log) - 1)
        self.viewer_step = action_viewer_step
        if self.env.done():
            self.viewer_step = max(0, len(self.env.mjai_log) - 1)
        return self.to_payload()

    def step_agent_actions(self) -> dict[str, Any]:
        if self.env.done():
            return self.to_payload()
        if self.human_seat in self.obs_map:
            raise ValueError("Human action is pending")
        if not self.obs_map:
            raise ValueError("No agent action is pending")

        actions = {player_id: self._choose_agent_action(player_id, obs) for player_id, obs in self.obs_map.items()}
        self._step(actions)
        self.viewer_step = max(0, len(self.env.mjai_log) - 1)
        return self.to_payload()

    def to_payload(self) -> dict[str, Any]:
        done = self.env.done()
        record = self._finalize_record() if done else None
        pending_player = self.human_seat if not done and self.human_seat in self.obs_map else None
        can_step = not done and pending_player is None and bool(self.obs_map)
        legal_actions = []
        if pending_player is not None:
            legal_actions = _human_action_options(self.obs_map[self.human_seat])

        return {
            "match_id": self.match_id,
            "seed": self.seed,
            "players": self.players,
            "game_mode": game_mode_name(self.game_mode),
            "human_seat": self.human_seat,
            "human_seat_name": SEAT_LABELS_ZH[self.human_seat],
            "done": done,
            "pending_player": pending_player,
            "can_step": can_step,
            "legal_actions": legal_actions,
            "recent_public_actions": _recent_public_action_labels(self.env.mjai_log),
            "viewer_events": _masked_log_for_player(self.env.mjai_log, self.human_seat),
            "viewer_step": self.viewer_step if self.viewer_step is not None else max(0, len(self.env.mjai_log) - 1),
            "viewer_html": self._viewer_html(),
            "step_count": self.step_count,
            "event_count": len(self.env.mjai_log),
            "visible_state_failures": self.visible_state_failures,
            "unsupported_action_fallbacks": self.unsupported_action_fallbacks,
            "random_action_fallbacks": self.random_action_fallbacks,
            "final_scores": list(self.env.scores()),
            "final_ranks": list(self.env.ranks()),
            "rounds": self.env.get_viewer().summary() if done else [],
            "simulation": record.to_summary() if record is not None else None,
        }

    def _advance_until_human_or_done(self) -> None:
        while not self.env.done() and self.human_seat not in self.obs_map:
            actions = {player_id: self._choose_agent_action(player_id, obs) for player_id, obs in self.obs_map.items()}
            self._step(actions)

    def _choose_agent_action(self, player_id: int, obs):
        agent = self.agents[player_id]
        if agent is None:
            raise RuntimeError("Human seat cannot be auto-played")
        visible_state = self.visible_states[player_id]
        mjai_events = self.service._masked_events_for_player(self.env.mjai_log, player_id, self.agent_log_offsets[player_id])
        self.agent_log_offsets[player_id] = len(self.env.mjai_log)
        action, meta = agent.choose_action(obs, visible_state, mjai_events=mjai_events)
        self._accumulate_action_meta(meta)
        return action

    def _accumulate_action_meta(self, meta: dict[str, Any]) -> None:
        if meta.get("fallback") == "unsupported_legal_actions":
            self.unsupported_action_fallbacks += 1
            self.random_action_fallbacks += 1
        elif meta.get("fallback") in {"random_agent", "visible_state_unavailable", "random_no_discard_path"}:
            self.random_action_fallbacks += 1

    def _step(self, actions: dict[int, Any]) -> None:
        self.obs_map = self.env.step(actions) or {}
        self.processed_log_len = self.service._apply_new_events(
            self.env.mjai_log,
            self.processed_log_len,
            self.visible_states,
            self.visible_state_failures,
        )
        self.step_count += 1

    def _viewer_html(self) -> str:
        latest_step = max(0, len(self.env.mjai_log) - 1)
        step = self.viewer_step if self.viewer_step is not None else latest_step
        return _viewer_html_from_masked_log(
            self.env.mjai_log,
            self.human_seat,
            step=step,
            freeze=False,
        )

    def _finalize_record(self) -> SimulationRecord:
        if self.final_record is not None:
            return self.final_record
        rounds = self.env.get_viewer().summary()
        simulation_id = f"sim-{int(time.time() * 1000)}"
        self.final_record = SimulationRecord(
            simulation_id=simulation_id,
            seed=self.seed,
            players=self.players,
            game_mode=game_mode_name(self.game_mode),
            final_scores=list(self.env.scores()),
            final_ranks=list(self.env.ranks()),
            rounds=rounds,
            step_count=self.step_count,
            event_count=len(self.env.mjai_log),
            visible_state_failures=self.visible_state_failures,
            unsupported_action_fallbacks=self.unsupported_action_fallbacks,
            random_action_fallbacks=self.random_action_fallbacks,
            viewer_html=self._viewer_html(),
            mjai_log=list(self.env.mjai_log),
            created_at=time.time(),
            perspective=self.human_seat,
        )
        self.service.simulations.add(self.final_record)
        self.close()
        return self.final_record


class SelfPlayService:
    def __init__(self, repo_root: str | Path, max_saved_simulations: int = 8, device: str | torch.device | None = None) -> None:
        self.repo_root = Path(repo_root)
        if device is None or str(device) == "auto":
            resolved_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            resolved_device = torch.device(device)
        self.device = resolved_device
        self.model_cache: dict[str, PolicyNetwork] = {}
        self.simulations = SimulationStore(capacity=max_saved_simulations)
        self.interactive_matches = InteractiveMatchStore(capacity=max_saved_simulations)

    def discover_checkpoints(self) -> list[str]:
        checkpoints: list[str] = []
        for path in sorted((self.repo_root / "runs").glob("**/*.pt")):
            if path.suffix not in SUPPORTED_CHECKPOINT_SUFFIXES:
                continue
            checkpoints.append(path.relative_to(self.repo_root).as_posix())

        def sort_key(value: str):
            parts = value.split("/")
            name = parts[-1]
            priority = 2
            if name == "best.pt":
                priority = 0
            elif name == "latest.pt":
                priority = 1
            return (priority, value)

        return sorted(checkpoints, key=sort_key)

    def checkpoint_options(self) -> list[dict[str, str]]:
        options = [
            {"value": RANDOM_AGENT_ID, "label": "随机智能体"},
            {"value": GREEDY_AGENT_ID, "label": "贪心牌效智能体"},
        ]
        for external_spec in self.discover_external_agents():
            options.append({"value": external_spec.agent_id, "label": external_spec.label})
        for checkpoint in self.discover_checkpoints():
            options.append({"value": checkpoint, "label": checkpoint})
        return options

    def default_agent_selection(self) -> list[str]:
        checkpoints = self.discover_checkpoints()
        default_value = checkpoints[0] if checkpoints else RANDOM_AGENT_ID
        return [default_value] * 4

    def discover_external_agents(self) -> list[ExternalMjaiAgentSpec]:
        specs: list[ExternalMjaiAgentSpec] = []
        mortal_spec = self._resolve_mortal_agent_spec()
        if mortal_spec is not None:
            specs.append(mortal_spec)
        return specs

    def _resolve_mortal_agent_spec(self) -> ExternalMjaiAgentSpec | None:
        command_template = os.getenv("MAJIANG_MORTAL_COMMAND")
        model_dir = os.getenv("MAJIANG_MORTAL_MODEL_DIR")
        if not command_template and not model_dir:
            return None

        if not command_template and model_dir:
            image = os.getenv("MAJIANG_MORTAL_IMAGE", "mortal")
            model_dir_path = Path(model_dir).expanduser()
            if not model_dir_path.is_absolute():
                model_dir_path = (self.repo_root / model_dir_path).resolve()
            else:
                model_dir_path = model_dir_path.resolve()
            command_template = f"docker run -i --rm -v {shlex.quote(str(model_dir_path))}:/mnt {shlex.quote(image)} {{seat}}"

        cwd_value = os.getenv("MAJIANG_MORTAL_WORKDIR")
        cwd = None
        if cwd_value:
            cwd_path = Path(cwd_value).expanduser()
            if not cwd_path.is_absolute():
                cwd = (self.repo_root / cwd_path).resolve()
            else:
                cwd = cwd_path.resolve()

        timeout_sec = float(os.getenv("MAJIANG_MORTAL_TIMEOUT_SEC", "5.0"))
        label = os.getenv("MAJIANG_MORTAL_LABEL", "Mortal")
        return ExternalMjaiAgentSpec(
            agent_id=MORTAL_AGENT_ID,
            label=label,
            command_template=command_template,
            timeout_sec=timeout_sec,
            cwd=cwd,
        )

    def _external_agent_spec_by_id(self, agent_id: str) -> ExternalMjaiAgentSpec | None:
        for spec in self.discover_external_agents():
            if spec.agent_id == agent_id:
                return spec
        return None

    def _masked_events_for_player(self, mjai_log: list[dict[str, Any]], player_id: int, start_offset: int) -> list[dict[str, Any]]:
        return [_mask_mjai_event_for_player(event, player_id) for event in mjai_log[start_offset:]]

    def _load_model(self, checkpoint_rel_path: str) -> PolicyNetwork:
        model = self.model_cache.get(checkpoint_rel_path)
        if model is not None:
            return model

        checkpoint_path = self.repo_root / checkpoint_rel_path
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        model = build_policy_network(input_dim=FEATURE_SPEC.feature_dim, checkpoint=checkpoint).to(self.device)
        model.load_state_dict(checkpoint["model"])
        model.eval()
        self.model_cache[checkpoint_rel_path] = model
        return model

    def _create_agent(self, agent_id: str, seat_index: int, seed: int):
        if agent_id == RANDOM_AGENT_ID:
            return RandomPolicy(seed + seat_index * 10007)
        if agent_id == GREEDY_AGENT_ID:
            return GreedyEfficiencyPolicy(seed + seat_index * 10007)
        external_spec = self._external_agent_spec_by_id(agent_id)
        if external_spec is not None:
            return ExternalMjaiPolicy(spec=external_spec, seat_index=seat_index)
        checkpoint_path = self.repo_root / agent_id
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {agent_id}")
        model = self._load_model(agent_id)
        return CheckpointPolicy(checkpoint_path=checkpoint_path, model=model, device=self.device)

    def start_interactive_match(
        self,
        player_specs: list[str],
        human_seat: int,
        seed: int | None = None,
        game_mode: str | GameType | None = None,
    ) -> dict[str, Any]:
        if len(player_specs) != 4:
            raise ValueError("Exactly four player specs are required")
        if human_seat < 0 or human_seat >= 4:
            raise ValueError("Human seat must be between 0 and 3")
        resolved_game_mode = normalize_game_mode(game_mode)

        valid_options = {option["value"] for option in self.checkpoint_options()}
        normalized_players = []
        for seat_index, spec in enumerate(player_specs):
            if seat_index == human_seat:
                normalized_players.append(HUMAN_AGENT_ID)
                continue
            if spec == HUMAN_AGENT_ID:
                raise ValueError("Only one human player is supported")
            if spec not in valid_options:
                raise ValueError(f"Unsupported agent spec: {spec}")
            normalized_players.append(spec)

        if seed is None:
            seed = int(time.time() * 1000) % (2**31 - 1)

        match = InteractiveMatch(
            service=self,
            players=normalized_players,
            human_seat=human_seat,
            seed=seed,
            game_mode=resolved_game_mode,
        )
        self.interactive_matches.add(match)
        return match.to_payload()

    def interactive_match_state(self, match_id: str) -> dict[str, Any]:
        match = self.interactive_matches.get(match_id)
        if match is None:
            raise KeyError(f"Unknown interactive match id: {match_id}")
        return match.to_payload()

    def submit_interactive_action(self, match_id: str, action_index: int) -> dict[str, Any]:
        match = self.interactive_matches.get(match_id)
        if match is None:
            raise KeyError(f"Unknown interactive match id: {match_id}")
        return match.submit_human_action(action_index)

    def step_interactive_match(self, match_id: str) -> dict[str, Any]:
        match = self.interactive_matches.get(match_id)
        if match is None:
            raise KeyError(f"Unknown interactive match id: {match_id}")
        return match.step_agent_actions()

    def run_match(
        self,
        player_specs: list[str],
        seed: int | None = None,
        game_mode: str | GameType | None = None,
    ) -> SimulationRecord:
        if len(player_specs) != 4:
            raise ValueError("Exactly four player specs are required")
        resolved_game_mode = normalize_game_mode(game_mode)

        normalized_players = []
        valid_options = {option["value"] for option in self.checkpoint_options()}
        for spec in player_specs:
            if spec not in valid_options:
                raise ValueError(f"Unsupported agent spec: {spec}")
            normalized_players.append(spec)

        if seed is None:
            seed = int(time.time() * 1000) % (2**31 - 1)

        agents = [self._create_agent(spec, seat_index=i, seed=seed) for i, spec in enumerate(normalized_players)]

        try:
            env = RiichiEnv(game_mode=resolved_game_mode, seed=seed)
            obs_map = env.reset(seed=seed)
            visible_states: list[VisibleState | None] = [VisibleState(player_id=i) for i in range(4)]
            visible_state_failures = [0, 0, 0, 0]
            unsupported_action_fallbacks = 0
            random_action_fallbacks = 0
            step_count = 0
            processed_log_len = 0
            agent_log_offsets = [0, 0, 0, 0]

            processed_log_len = self._apply_new_events(env.mjai_log, processed_log_len, visible_states, visible_state_failures)

            while not env.done():
                actions = {}
                for player_id, obs in obs_map.items():
                    visible_state = visible_states[player_id]
                    mjai_events = self._masked_events_for_player(env.mjai_log, player_id, agent_log_offsets[player_id])
                    agent_log_offsets[player_id] = len(env.mjai_log)
                    action, meta = agents[player_id].choose_action(obs, visible_state, mjai_events=mjai_events)
                    if meta.get("fallback") == "unsupported_legal_actions":
                        unsupported_action_fallbacks += 1
                        random_action_fallbacks += 1
                    elif meta.get("fallback") in {"random_agent", "visible_state_unavailable", "random_no_discard_path"}:
                        random_action_fallbacks += 1
                    actions[player_id] = action

                obs_map = env.step(actions)
                processed_log_len = self._apply_new_events(env.mjai_log, processed_log_len, visible_states, visible_state_failures)
                step_count += 1

            viewer_html = env.get_viewer().show(perspective=None, freeze=False).data
            rounds = env.get_viewer().summary()
            simulation_id = f"sim-{int(time.time() * 1000)}"
            record = SimulationRecord(
                simulation_id=simulation_id,
                seed=seed,
                players=normalized_players,
                game_mode=game_mode_name(resolved_game_mode),
                final_scores=list(env.scores()),
                final_ranks=list(env.ranks()),
                rounds=rounds,
                step_count=step_count,
                event_count=len(env.mjai_log),
                visible_state_failures=visible_state_failures,
                unsupported_action_fallbacks=unsupported_action_fallbacks,
                random_action_fallbacks=random_action_fallbacks,
                viewer_html=viewer_html,
                mjai_log=list(env.mjai_log),
                created_at=time.time(),
            )
            self.simulations.add(record)
            return record
        finally:
            for agent in agents:
                close_method = getattr(agent, "close", None)
                if callable(close_method):
                    close_method()

    def _apply_new_events(
        self,
        mjai_log: list[dict[str, Any]],
        processed_log_len: int,
        visible_states: list[VisibleState | None],
        visible_state_failures: list[int],
    ) -> int:
        for event in mjai_log[processed_log_len:]:
            for player_id, state in enumerate(visible_states):
                if state is None:
                    continue
                try:
                    state.apply_event(event)
                except Exception as exc:  # pragma: no cover - defensive runtime fallback
                    LOGGER.warning(
                        "Self-play visible state disabled for player=%s due to event=%s error=%s",
                        player_id,
                        event,
                        exc,
                    )
                    visible_states[player_id] = None
                    visible_state_failures[player_id] += 1
        return len(mjai_log)
