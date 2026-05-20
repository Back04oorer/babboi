from __future__ import annotations

import argparse
import json
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from .actions import ACTION_TYPE_TO_INDEX
from .features import encode_model_inputs
from .selfplay import SEAT_NAMES, ActionSignature, CheckpointPolicy, SelfPlayService, _action_signature
from .state import VisibleState
from .tournament import (
    GAME_MODE_BY_NAME,
    _accumulate_match_result,
    _build_summary,
    _new_accumulator,
    _print_progress_line,
    normalize_agent_spec,
    run_single_match,
    seat_assignment_for_match,
)
from .utils import LOGGER, configure_logging


CALIBRATED_PREFIX = "__calibrated_checkpoint__:"
PARTICIPANT_ALIASES = {
    "0": 0,
    "east": 0,
    "e": 0,
    "primary": 0,
    "1": 1,
    "south": 1,
    "s": 1,
    "2": 2,
    "west": 2,
    "w": 2,
    "3": 3,
    "north": 3,
    "n": 3,
}


@dataclass(frozen=True)
class CalibrationMargins:
    chi: float = 0.0
    pon: float = 0.0
    kan: float = 0.0
    riichi: float = 0.0

    def as_dict(self) -> dict[str, float]:
        return {
            "chi": float(self.chi),
            "pon": float(self.pon),
            "kan": float(self.kan),
            "riichi": float(self.riichi),
        }

    def penalty_for_action_type(self, action_type: int) -> float:
        if action_type == ACTION_TYPE_TO_INDEX["chi"]:
            return float(self.chi)
        if action_type == ACTION_TYPE_TO_INDEX["pon"]:
            return float(self.pon)
        if action_type == ACTION_TYPE_TO_INDEX["kan"]:
            return float(self.kan)
        if action_type == ACTION_TYPE_TO_INDEX["riichi"]:
            return float(self.riichi)
        return 0.0


def signature_scores(
    logits: dict[str, torch.Tensor],
    signature: ActionSignature,
    margins: CalibrationMargins,
) -> tuple[float, float, float]:
    action_logits = logits["action_type"][0].detach().cpu()
    discard_logits = logits["discard"][0].detach().cpu()
    call_logits = logits["call_detail"][0].detach().cpu()

    raw_score = float(action_logits[signature.action_type].item())
    if signature.discard_tile is not None:
        raw_score += float(discard_logits[signature.discard_tile].item())
    if signature.call_detail is not None:
        raw_score += float(call_logits[signature.call_detail].item())

    penalty = margins.penalty_for_action_type(signature.action_type)
    return raw_score, penalty, raw_score - penalty


def parse_calibrate_participants(values: list[str] | None) -> set[int]:
    if not values:
        return {0}

    parsed: set[int] = set()
    for value in values:
        lowered = value.strip().lower()
        if lowered == "all":
            return {0, 1, 2, 3}
        if lowered not in PARTICIPANT_ALIASES:
            choices = ", ".join(sorted(set(PARTICIPANT_ALIASES) | {"all"}))
            raise ValueError(f"Unsupported --calibrate value: {value}. Expected one of: {choices}")
        parsed.add(PARTICIPANT_ALIASES[lowered])
    return parsed


def mark_calibrated(agent_id: str) -> str:
    return f"{CALIBRATED_PREFIX}{agent_id}"


def unmark_calibrated(agent_id: str) -> str:
    if not agent_id.startswith(CALIBRATED_PREFIX):
        return agent_id
    return agent_id[len(CALIBRATED_PREFIX) :]


class CalibratedCheckpointPolicy(CheckpointPolicy):
    def __init__(self, checkpoint_path: Path, model, device: torch.device, margins: CalibrationMargins) -> None:
        super().__init__(checkpoint_path=checkpoint_path, model=model, device=device)
        self.margins = margins

    def choose_action(self, obs, visible_state: VisibleState | None, mjai_events: list[dict[str, Any]] | None = None):
        legal_actions = obs.legal_actions()
        if visible_state is None:
            return random.choice(legal_actions), {
                "policy": str(self.checkpoint_path),
                "calibrated": True,
                "calibration_margins": self.margins.as_dict(),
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

        best_action = None
        best_signature = None
        best_raw_score = float("-inf")
        best_penalty = 0.0
        best_score = float("-inf")
        unsupported = 0

        for action in legal_actions:
            signature = _action_signature(action)
            if signature is None:
                unsupported += 1
                continue
            raw_score, penalty, calibrated_score = signature_scores(logits, signature, self.margins)
            if best_action is None or calibrated_score > best_score:
                best_action = action
                best_signature = signature
                best_raw_score = raw_score
                best_penalty = penalty
                best_score = calibrated_score

        if best_action is None:
            return random.choice(legal_actions), {
                "policy": str(self.checkpoint_path),
                "calibrated": True,
                "calibration_margins": self.margins.as_dict(),
                "fallback": "unsupported_legal_actions",
                "unsupported_action_count": unsupported,
            }

        meta = {
            "policy": str(self.checkpoint_path),
            "calibrated": True,
            "calibration_margins": self.margins.as_dict(),
            "score": best_score,
            "raw_score": best_raw_score,
            "calibration_penalty": best_penalty,
            "fallback": None,
            "action_type": best_signature.action_type if best_signature is not None else None,
            "discard_tile": best_signature.discard_tile if best_signature is not None else None,
            "call_detail": best_signature.call_detail if best_signature is not None else None,
            "unsupported_action_count": unsupported,
        }
        return best_action, meta


class CalibratedSelfPlayService(SelfPlayService):
    def __init__(self, *args, margins: CalibrationMargins, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.calibration_margins = margins

    def _create_agent(self, agent_id: str, seat_index: int, seed: int):
        if not agent_id.startswith(CALIBRATED_PREFIX):
            return super()._create_agent(agent_id, seat_index=seat_index, seed=seed)

        base_agent_id = unmark_calibrated(agent_id)
        checkpoint_path = self.repo_root / base_agent_id
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {base_agent_id}")
        model = self._load_model(base_agent_id)
        return CalibratedCheckpointPolicy(
            checkpoint_path=checkpoint_path,
            model=model,
            device=self.device,
            margins=self.calibration_margins,
        )


def run_calibrated_tournament(
    *,
    service: CalibratedSelfPlayService,
    player_specs: list[str],
    calibrated_participants: set[int],
    matches: int,
    seed_base: int,
    game_mode,
    report_every: int = 0,
    rotate_seats: bool = False,
    show_progress: bool = True,
) -> dict[str, Any]:
    if len(player_specs) != 4:
        raise ValueError("Exactly four player specs are required")
    if matches <= 0:
        raise ValueError("matches must be positive")

    normalized_players = [normalize_agent_spec(service, spec) for spec in player_specs]
    for participant_idx in calibrated_participants:
        checkpoint_path = service.repo_root / normalized_players[participant_idx]
        if not checkpoint_path.exists() or checkpoint_path.suffix != ".pt":
            raise ValueError(f"Calibrated participant must be a checkpoint path: {SEAT_NAMES[participant_idx]}")

    started_at = time.time()
    progress_enabled = show_progress and sys.stderr.isatty() and matches > 1
    accumulator = _new_accumulator()
    next_report_at = report_every if report_every > 0 else None

    for match_index in range(matches):
        seed = seed_base + match_index
        seat_to_participant = seat_assignment_for_match(match_index, rotate_seats)
        seated_players = []
        for participant_idx in seat_to_participant:
            agent_id = normalized_players[participant_idx]
            if participant_idx in calibrated_participants:
                agent_id = mark_calibrated(agent_id)
            seated_players.append(agent_id)

        result = run_single_match(service, seated_players, seed=seed, game_mode=game_mode)
        _accumulate_match_result(accumulator, result, seat_to_participant)

        current = accumulator["completed_matches"]
        primary_avg_score = accumulator["participant_score_totals"][0] / current
        primary_avg_rank = accumulator["participant_rank_totals"][0] / current

        if progress_enabled:
            _print_progress_line(current, matches, started_at, primary_avg_score, primary_avg_rank)
        if next_report_at is not None and current >= next_report_at:
            elapsed = time.time() - started_at
            if progress_enabled:
                print(file=sys.stderr, flush=True)
            LOGGER.info(
                "Progress %s/%s matches | Primary avg_score=%.1f avg_rank=%.3f | %.2f matches/s",
                current,
                matches,
                primary_avg_score,
                primary_avg_rank,
                current / max(elapsed, 1.0e-6),
            )
            next_report_at += report_every

    if progress_enabled:
        print(file=sys.stderr, flush=True)

    elapsed = time.time() - started_at
    summary = _build_summary(
        accumulator=accumulator,
        normalized_players=normalized_players,
        matches=matches,
        seed_base=seed_base,
        game_mode=game_mode,
        rotate_seats=rotate_seats,
        elapsed=elapsed,
    )
    summary["calibration"] = {
        "margins": service.calibration_margins.as_dict(),
        "calibrated_participants": [SEAT_NAMES[idx] for idx in sorted(calibrated_participants)],
    }
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a tournament with inference-time action calibration")
    parser.add_argument("--east", required=True, help="Agent for East input slot")
    parser.add_argument("--south", required=True, help="Agent for South input slot")
    parser.add_argument("--west", required=True, help="Agent for West input slot")
    parser.add_argument("--north", required=True, help="Agent for North input slot")
    parser.add_argument("--matches", type=int, default=100)
    parser.add_argument("--seed_base", type=int, default=0)
    parser.add_argument("--game_mode", choices=sorted(GAME_MODE_BY_NAME.keys()), default="hanchan")
    parser.add_argument("--report_every", type=int, default=50)
    parser.add_argument("--rotate_seats", action="store_true")
    parser.add_argument("--no_progress_bar", action="store_true")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--calibrate", nargs="+", default=["east"], help="Input slots to calibrate: east/south/west/north/all")
    parser.add_argument("--chi_margin", type=float, default=0.0)
    parser.add_argument("--pon_margin", type=float, default=0.0)
    parser.add_argument("--kan_margin", type=float, default=0.0)
    parser.add_argument("--riichi_margin", type=float, default=0.0)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--log_level", default="INFO")
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    configure_logging(args.log_level)

    margins = CalibrationMargins(
        chi=args.chi_margin,
        pon=args.pon_margin,
        kan=args.kan_margin,
        riichi=args.riichi_margin,
    )
    calibrated_participants = parse_calibrate_participants(args.calibrate)
    repo_root = Path(__file__).resolve().parents[1]
    service = CalibratedSelfPlayService(
        repo_root=repo_root,
        max_saved_simulations=1,
        device=args.device,
        margins=margins,
    )
    players = [args.east, args.south, args.west, args.north]
    summary = run_calibrated_tournament(
        service=service,
        player_specs=players,
        calibrated_participants=calibrated_participants,
        matches=args.matches,
        seed_base=args.seed_base,
        game_mode=GAME_MODE_BY_NAME[args.game_mode],
        report_every=args.report_every,
        rotate_seats=args.rotate_seats,
        show_progress=not args.no_progress_bar,
    )

    payload = json.dumps(summary, ensure_ascii=False, indent=2)
    print(payload)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(payload + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
