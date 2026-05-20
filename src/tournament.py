from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from riichienv import RiichiEnv
from riichienv.game_mode import GameType

from .selfplay import GREEDY_AGENT_ID, MORTAL_AGENT_ID, RANDOM_AGENT_ID, SEAT_NAMES, SelfPlayService
from .state import VisibleState
from .utils import LOGGER, configure_logging


GAME_MODE_BY_NAME = {
    "ikkyoku": GameType.YON_IKKYOKU,
    "tonpu": GameType.YON_TONPUSEN,
    "hanchan": GameType.YON_HANCHAN,
}
AGENT_ALIASES = {
    "random": RANDOM_AGENT_ID,
    "greedy": GREEDY_AGENT_ID,
    "mortal": MORTAL_AGENT_ID,
}


def normalize_agent_spec(service: SelfPlayService, value: str) -> str:
    normalized = AGENT_ALIASES.get(value, value)
    valid_options = {option["value"] for option in service.checkpoint_options()}
    if normalized not in valid_options:
        raise ValueError(f"Unsupported agent spec: {value}")
    return normalized


def seat_assignment_for_match(match_index: int, rotate_seats: bool) -> list[int]:
    if not rotate_seats:
        return [0, 1, 2, 3]
    rotation = match_index % 4
    return [(seat - rotation) % 4 for seat in range(4)]


def run_single_match(service: SelfPlayService, player_specs: list[str], seed: int, game_mode: GameType) -> dict[str, Any]:
    agents = [service._create_agent(spec, seat_index=i, seed=seed) for i, spec in enumerate(player_specs)]

    try:
        env = RiichiEnv(game_mode=game_mode, seed=seed)
        obs_map = env.reset(seed=seed)
        visible_states: list[VisibleState | None] = [VisibleState(player_id=i) for i in range(4)]
        visible_state_failures = [0, 0, 0, 0]
        unsupported_action_fallbacks = 0
        random_action_fallbacks = 0
        step_count = 0
        processed_log_len = 0
        agent_log_offsets = [0, 0, 0, 0]

        processed_log_len = service._apply_new_events(env.mjai_log, processed_log_len, visible_states, visible_state_failures)

        while not env.done():
            actions = {}
            for player_id, obs in obs_map.items():
                visible_state = visible_states[player_id]
                mjai_events = service._masked_events_for_player(env.mjai_log, player_id, agent_log_offsets[player_id])
                agent_log_offsets[player_id] = len(env.mjai_log)
                action, meta = agents[player_id].choose_action(obs, visible_state, mjai_events=mjai_events)
                if meta.get("fallback") == "unsupported_legal_actions":
                    unsupported_action_fallbacks += 1
                    random_action_fallbacks += 1
                elif meta.get("fallback") in {"random_agent", "visible_state_unavailable", "random_no_discard_path"}:
                    random_action_fallbacks += 1
                actions[player_id] = action

            obs_map = env.step(actions)
            processed_log_len = service._apply_new_events(env.mjai_log, processed_log_len, visible_states, visible_state_failures)
            step_count += 1

        return {
            "scores": list(env.scores()),
            "ranks": list(env.ranks()),
            "step_count": step_count,
            "event_count": len(env.mjai_log),
            "visible_state_failures": visible_state_failures,
            "unsupported_action_fallbacks": unsupported_action_fallbacks,
            "random_action_fallbacks": random_action_fallbacks,
        }
    finally:
        for agent in agents:
            close_method = getattr(agent, "close", None)
            if callable(close_method):
                close_method()


def _rank_histogram_dict(histogram: list[int]) -> dict[str, int]:
    return {str(rank + 1): int(histogram[rank]) for rank in range(4)}


def _rate(numerator: int, denominator: int) -> float:
    return float(numerator) / float(denominator) if denominator > 0 else 0.0


def _format_eta(seconds: float) -> str:
    seconds = max(0, int(seconds))
    minutes, sec = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    if hours > 0:
        return f"{hours:d}:{minutes:02d}:{sec:02d}"
    return f"{minutes:02d}:{sec:02d}"


def _print_progress_line(current: int, total: int, started_at: float, avg_score: float, avg_rank: float) -> None:
    elapsed = max(time.time() - started_at, 1.0e-6)
    matches_per_sec = current / elapsed
    ratio = current / total
    width = 28
    filled = min(width, int(ratio * width))
    bar = "#" * filled + "-" * (width - filled)
    remaining = max(total - current, 0)
    eta = remaining / matches_per_sec if matches_per_sec > 0 else 0.0
    line = (
        f"\r[{bar}] {current}/{total} {ratio * 100:5.1f}% | "
        f"{matches_per_sec:4.2f} match/s | ETA {_format_eta(eta)} | "
        f"Primary avg_score={avg_score:8.1f} avg_rank={avg_rank:.3f}"
    )
    print(line, end="", file=sys.stderr, flush=True)


def _new_accumulator() -> dict[str, Any]:
    return {
        "completed_matches": 0,
        "seat_score_totals": [0.0, 0.0, 0.0, 0.0],
        "seat_rank_totals": [0.0, 0.0, 0.0, 0.0],
        "seat_rank_histograms": [[0, 0, 0, 0] for _ in range(4)],
        "seat_visible_failure_totals": [0, 0, 0, 0],
        "seat_participant_histograms": [[0, 0, 0, 0] for _ in range(4)],
        "participant_score_totals": [0.0, 0.0, 0.0, 0.0],
        "participant_rank_totals": [0.0, 0.0, 0.0, 0.0],
        "participant_rank_histograms": [[0, 0, 0, 0] for _ in range(4)],
        "participant_visible_failure_totals": [0, 0, 0, 0],
        "participant_seat_histograms": [[0, 0, 0, 0] for _ in range(4)],
        "total_steps": 0,
        "total_events": 0,
        "total_unsupported_fallbacks": 0,
        "total_random_fallbacks": 0,
    }


def _accumulate_match_result(acc: dict[str, Any], result: dict[str, Any], seat_to_participant: list[int]) -> None:
    for seat in range(4):
        score = int(result["scores"][seat])
        rank = int(result["ranks"][seat])
        visible_failures = int(result["visible_state_failures"][seat])
        participant_idx = seat_to_participant[seat]

        acc["seat_score_totals"][seat] += score
        acc["seat_rank_totals"][seat] += rank
        acc["seat_rank_histograms"][seat][rank - 1] += 1
        acc["seat_visible_failure_totals"][seat] += visible_failures
        acc["seat_participant_histograms"][seat][participant_idx] += 1

        acc["participant_score_totals"][participant_idx] += score
        acc["participant_rank_totals"][participant_idx] += rank
        acc["participant_rank_histograms"][participant_idx][rank - 1] += 1
        acc["participant_visible_failure_totals"][participant_idx] += visible_failures
        acc["participant_seat_histograms"][participant_idx][seat] += 1

    acc["completed_matches"] += 1
    acc["total_steps"] += int(result["step_count"])
    acc["total_events"] += int(result["event_count"])
    acc["total_unsupported_fallbacks"] += int(result["unsupported_action_fallbacks"])
    acc["total_random_fallbacks"] += int(result["random_action_fallbacks"])


def _merge_accumulators(target: dict[str, Any], source: dict[str, Any]) -> None:
    target["completed_matches"] += source["completed_matches"]
    target["total_steps"] += source["total_steps"]
    target["total_events"] += source["total_events"]
    target["total_unsupported_fallbacks"] += source["total_unsupported_fallbacks"]
    target["total_random_fallbacks"] += source["total_random_fallbacks"]

    for key in (
        "seat_score_totals",
        "seat_rank_totals",
        "seat_visible_failure_totals",
        "participant_score_totals",
        "participant_rank_totals",
        "participant_visible_failure_totals",
    ):
        for idx in range(4):
            target[key][idx] += source[key][idx]

    for key in (
        "seat_rank_histograms",
        "seat_participant_histograms",
        "participant_rank_histograms",
        "participant_seat_histograms",
    ):
        for outer in range(4):
            for inner in range(4):
                target[key][outer][inner] += source[key][outer][inner]


def _build_summary(
    *,
    accumulator: dict[str, Any],
    normalized_players: list[str],
    matches: int,
    seed_base: int,
    game_mode: GameType,
    rotate_seats: bool,
    elapsed: float,
) -> dict[str, Any]:
    seat_results = []
    for seat, seat_name in enumerate(SEAT_NAMES):
        histogram = accumulator["seat_rank_histograms"][seat]
        participant_histogram = {
            SEAT_NAMES[idx]: int(count) for idx, count in enumerate(accumulator["seat_participant_histograms"][seat])
        }
        agent_histogram: dict[str, int] = {}
        for participant_idx, count in enumerate(accumulator["seat_participant_histograms"][seat]):
            agent_name = normalized_players[participant_idx]
            agent_histogram[agent_name] = agent_histogram.get(agent_name, 0) + int(count)
        seat_results.append(
            {
                "seat": seat_name,
                "agent": normalized_players[seat] if not rotate_seats else None,
                "avg_score": accumulator["seat_score_totals"][seat] / matches,
                "avg_rank": accumulator["seat_rank_totals"][seat] / matches,
                "rank_histogram": _rank_histogram_dict(histogram),
                "top1_rate": _rate(histogram[0], matches),
                "top2_rate": _rate(histogram[0] + histogram[1], matches),
                "last_rate": _rate(histogram[3], matches),
                "visible_state_failures": accumulator["seat_visible_failure_totals"][seat],
                "participant_histogram": participant_histogram,
                "agent_histogram": agent_histogram,
            }
        )

    participant_results = []
    for participant_idx, input_slot_name in enumerate(SEAT_NAMES):
        histogram = accumulator["participant_rank_histograms"][participant_idx]
        seat_histogram = {
            SEAT_NAMES[seat]: int(count) for seat, count in enumerate(accumulator["participant_seat_histograms"][participant_idx])
        }
        participant_results.append(
            {
                "input_slot": input_slot_name,
                "agent": normalized_players[participant_idx],
                "matches": matches,
                "avg_score": accumulator["participant_score_totals"][participant_idx] / matches,
                "avg_rank": accumulator["participant_rank_totals"][participant_idx] / matches,
                "rank_histogram": _rank_histogram_dict(histogram),
                "seat_histogram": seat_histogram,
                "top1_rate": _rate(histogram[0], matches),
                "top2_rate": _rate(histogram[0] + histogram[1], matches),
                "last_rate": _rate(histogram[3], matches),
                "visible_state_failures": accumulator["participant_visible_failure_totals"][participant_idx],
            }
        )

    return {
        "matches": matches,
        "players": normalized_players,
        "game_mode": game_mode.name,
        "seed_base": seed_base,
        "rotate_seats": rotate_seats,
        "rotation_cycle": 4 if rotate_seats else 1,
        "elapsed_sec": elapsed,
        "matches_per_sec": matches / max(elapsed, 1.0e-6),
        "avg_steps_per_match": accumulator["total_steps"] / matches,
        "avg_events_per_match": accumulator["total_events"] / matches,
        "unsupported_action_fallbacks": accumulator["total_unsupported_fallbacks"],
        "random_action_fallbacks": accumulator["total_random_fallbacks"],
        "seat_results": seat_results,
        "participant_results": participant_results,
    }


def _run_chunk_worker(
    *,
    repo_root: str,
    player_specs: list[str],
    match_indices: list[int],
    seed_base: int,
    game_mode_value: int,
    rotate_seats: bool,
    worker_device: str,
) -> dict[str, Any]:
    if worker_device != "cuda":
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        os.environ.setdefault("MKL_NUM_THREADS", "1")
        try:
            import torch

            torch.set_num_threads(1)
            torch.set_num_interop_threads(1)
        except Exception:
            pass
    service = SelfPlayService(repo_root=Path(repo_root), max_saved_simulations=1, device=worker_device)
    game_mode = GameType(game_mode_value)
    accumulator = _new_accumulator()

    for match_index in match_indices:
        seed = seed_base + match_index
        seat_to_participant = seat_assignment_for_match(match_index, rotate_seats)
        seated_players = [player_specs[participant_idx] for participant_idx in seat_to_participant]
        result = run_single_match(service, seated_players, seed=seed, game_mode=game_mode)
        _accumulate_match_result(accumulator, result, seat_to_participant)

    return accumulator


def _iter_match_chunks(matches: int, chunk_matches: int) -> list[list[int]]:
    chunk_matches = max(1, chunk_matches)
    return [list(range(start, min(start + chunk_matches, matches))) for start in range(0, matches, chunk_matches)]


def run_tournament(
    service: SelfPlayService,
    player_specs: list[str],
    matches: int,
    seed_base: int,
    game_mode: GameType,
    report_every: int = 0,
    rotate_seats: bool = False,
    show_progress: bool = True,
    num_workers: int = 1,
    chunk_matches: int = 8,
    worker_device: str = "auto",
) -> dict[str, Any]:
    if len(player_specs) != 4:
        raise ValueError("Exactly four player specs are required")
    if matches <= 0:
        raise ValueError("matches must be positive")
    if num_workers <= 0:
        raise ValueError("num_workers must be positive")
    if chunk_matches <= 0:
        raise ValueError("chunk_matches must be positive")

    normalized_players = [normalize_agent_spec(service, spec) for spec in player_specs]
    started_at = time.time()
    progress_enabled = show_progress and sys.stderr.isatty() and matches > 1
    accumulator = _new_accumulator()
    next_report_at = report_every if report_every > 0 else None

    if num_workers == 1:
        for match_index in range(matches):
            seed = seed_base + match_index
            seat_to_participant = seat_assignment_for_match(match_index, rotate_seats)
            seated_players = [normalized_players[participant_idx] for participant_idx in seat_to_participant]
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
    else:
        effective_worker_device = worker_device
        if effective_worker_device == "auto":
            effective_worker_device = "cpu"
        match_chunks = _iter_match_chunks(matches, chunk_matches)
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=num_workers, mp_context=ctx) as executor:
            futures = [
                executor.submit(
                    _run_chunk_worker,
                    repo_root=str(service.repo_root),
                    player_specs=normalized_players,
                    match_indices=chunk,
                    seed_base=seed_base,
                    game_mode_value=int(game_mode),
                    rotate_seats=rotate_seats,
                    worker_device=effective_worker_device,
                )
                for chunk in match_chunks
            ]
            for future in as_completed(futures):
                chunk_acc = future.result()
                _merge_accumulators(accumulator, chunk_acc)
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
                    while next_report_at is not None and current >= next_report_at:
                        next_report_at += report_every

    if progress_enabled:
        print(file=sys.stderr, flush=True)

    elapsed = time.time() - started_at
    return _build_summary(
        accumulator=accumulator,
        normalized_players=normalized_players,
        matches=matches,
        seed_base=seed_base,
        game_mode=game_mode,
        rotate_seats=rotate_seats,
        elapsed=elapsed,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run batch self-play evaluation for Mahjong agents")
    parser.add_argument("--east", required=True, help="Agent for East seat")
    parser.add_argument("--south", required=True, help="Agent for South seat")
    parser.add_argument("--west", required=True, help="Agent for West seat")
    parser.add_argument("--north", required=True, help="Agent for North seat")
    parser.add_argument("--matches", type=int, default=100)
    parser.add_argument("--seed_base", type=int, default=0)
    parser.add_argument("--game_mode", choices=sorted(GAME_MODE_BY_NAME.keys()), default="hanchan")
    parser.add_argument("--report_every", type=int, default=50)
    parser.add_argument("--rotate_seats", action="store_true")
    parser.add_argument("--no_progress_bar", action="store_true")
    parser.add_argument("--num_workers", type=int, default=1)
    parser.add_argument("--chunk_matches", type=int, default=8)
    parser.add_argument("--worker_device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--log_level", default="INFO")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_logging(args.log_level)
    repo_root = Path(__file__).resolve().parents[1]
    service_device = "auto" if args.num_workers == 1 else ("cpu" if args.worker_device == "auto" else args.worker_device)
    service = SelfPlayService(repo_root=repo_root, max_saved_simulations=1, device=service_device)
    players = [args.east, args.south, args.west, args.north]
    summary = run_tournament(
        service=service,
        player_specs=players,
        matches=args.matches,
        seed_base=args.seed_base,
        game_mode=GAME_MODE_BY_NAME[args.game_mode],
        report_every=args.report_every,
        rotate_seats=args.rotate_seats,
        show_progress=not args.no_progress_bar,
        num_workers=args.num_workers,
        chunk_matches=args.chunk_matches,
        worker_device=args.worker_device,
    )
    payload = json.dumps(summary, ensure_ascii=False, indent=2)
    print(payload)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(payload + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
