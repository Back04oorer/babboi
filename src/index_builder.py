from __future__ import annotations

import argparse
import json
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq
from riichienv import RiichiEnv

from .actions import encode_action_event
from .mjai_io import GameArchiveMember, discover_year_archives, list_archive_game_members, load_game_events
from .utils import LOGGER, configure_logging, ensure_dir, stable_game_id

TRIGGER_EVENT_TYPES = {"tsumo", "chi", "pon", "dahai", "kakan"}
RESPONSE_TRIGGER_TYPES = {"dahai", "kakan"}
DROP_DECISION = object()


@dataclass(frozen=True)
class BatchJob:
    archive_index: int
    num_archives: int
    zip_path: str
    zip_rel_path: str
    year: int
    member_names: list[str]
    archive_total_games: int
    archive_batch_end: int


@dataclass
class PendingDecision:
    decision_id: int
    game_id: str
    year: int
    kyoku_id: int
    player_id: int
    trigger_event_index: int
    window_kind: str
    trigger_type: str
    riichi_declared: bool = False

    def resolve_with_event(self, event: dict, event_index: int, next_event: dict | None = None) -> dict | None:
        event_type = event["type"]

        if self.window_kind == "response":
            if event_type in {"none", "pass"} and event.get("actor") == self.player_id:
                label = encode_action_event({"type": "none", "actor": self.player_id})
                return self._to_row(label, event_index)
            if event_type in {"chi", "pon", "daiminkan"}:
                if event.get("actor") == self.player_id:
                    label = encode_action_event(event)
                    return self._to_row(label, event_index)
                label = encode_action_event({"type": "none", "actor": self.player_id})
                return self._to_row(label, event_index)
            if event_type == "hora":
                if event.get("actor") == self.player_id:
                    label = encode_action_event(event)
                    return self._to_row(label, event_index)
                return None
            if event_type in {"tsumo", "ryukyoku", "end_kyoku", "end_game", "start_kyoku"}:
                label = encode_action_event({"type": "none", "actor": self.player_id})
                return self._to_row(label, event_index)
            return None

        if event_type in {"ryukyoku", "end_kyoku", "end_game", "start_kyoku"}:
            return DROP_DECISION
        if event.get("actor") != self.player_id:
            # Any other player's action means this self-action window has expired.
            if event_type in TRIGGER_EVENT_TYPES | {"daiminkan", "hora", "none", "pass"}:
                return DROP_DECISION
            return None
        if event_type == "reach":
            self.riichi_declared = True
            return None
        if event_type == "dahai":
            if self.riichi_declared:
                label = encode_action_event({"type": "reach", "actor": self.player_id}, next_event=event)
                return self._to_row(label, event_index)
            label = encode_action_event(event)
            return self._to_row(label, event_index)
        if event_type in {"ankan", "kakan", "hora"}:
            label = encode_action_event(event)
            return self._to_row(label, event_index)
        return None

    def _to_row(self, label, actual_event_index: int) -> dict:
        return {
            "decision_id": self.decision_id,
            "game_id": self.game_id,
            "year": self.year,
            "kyoku_id": self.kyoku_id,
            "trigger_event_index": self.trigger_event_index,
            "player_id": self.player_id,
            "window_kind": self.window_kind,
            "label_action_type": label.action_type,
            "label_discard_tile": label.discard_tile,
            "label_call_detail": label.call_detail,
            "actual_event_index": actual_event_index,
        }


def _decision_players_for_trigger(event: dict) -> list[int]:
    actor = int(event["actor"])
    if event["type"] in {"tsumo", "chi", "pon"}:
        return [actor]
    if event["type"] in {"dahai", "kakan"}:
        return [seat for seat in range(4) if seat != actor]
    return []


def _window_kind_for_trigger(event: dict) -> str:
    return "response" if event["type"] in RESPONSE_TRIGGER_TYPES else "self"


def build_index_for_game(
    member: GameArchiveMember,
    decision_id_start: int,
    archive: zipfile.ZipFile | None = None,
) -> tuple[dict, list[dict], int]:
    events = load_game_events(archive if archive is not None else member.zip_path, member.inner_file_name)
    env = RiichiEnv()
    game_id = stable_game_id(member.year, member.zip_rel_path, member.inner_file_name)
    decisions: list[dict] = []
    pending: list[PendingDecision] = []
    kyoku_id = -1
    next_decision_id = decision_id_start

    for event_index, event in enumerate(events):
        next_event = events[event_index + 1] if event_index + 1 < len(events) else None

        still_pending: list[PendingDecision] = []
        for item in pending:
            resolved = item.resolve_with_event(event, event_index, next_event=next_event)
            if resolved is DROP_DECISION:
                continue
            if resolved is not None:
                decisions.append(resolved)
            else:
                if event["type"] in {"tsumo", "ryukyoku", "end_kyoku", "end_game", "start_kyoku"} and item.window_kind == "response":
                    fallback = item._to_row(encode_action_event({"type": "none", "actor": item.player_id}), event_index)
                    decisions.append(fallback)
                else:
                    still_pending.append(item)
        pending = still_pending

        if event["type"] == "start_kyoku":
            kyoku_id += 1

        try:
            env.apply_event(event)
        except Exception as exc:  # pragma: no cover - kept for data robustness
            LOGGER.warning("Skipping invalid event in %s at index %s: %s", game_id, event_index, exc)
            break

        if event["type"] not in TRIGGER_EVENT_TYPES:
            continue

        for player_id in _decision_players_for_trigger(event):
            observation = env.get_observation(player_id)
            legal_actions = observation.legal_actions()
            if not legal_actions:
                continue
            pending.append(
                PendingDecision(
                    decision_id=next_decision_id,
                    game_id=game_id,
                    year=member.year,
                    kyoku_id=kyoku_id,
                    player_id=player_id,
                    trigger_event_index=event_index,
                    window_kind=_window_kind_for_trigger(event),
                    trigger_type=event["type"],
                )
            )
            next_decision_id += 1

    for unresolved in pending:
        if unresolved.window_kind == "self":
            continue
        fallback = unresolved._to_row(
            encode_action_event({"type": "none", "actor": unresolved.player_id}),
            actual_event_index=len(events) - 1,
        )
        decisions.append(fallback)

    game_row = {
        "game_id": game_id,
        "year": member.year,
        "zip_rel_path": member.zip_rel_path,
        "inner_file_name": member.inner_file_name,
        "num_events": len(events),
        "num_kyoku": kyoku_id + 1,
        "num_decisions": len(decisions),
    }
    return game_row, decisions, next_decision_id


def build_index_for_batch(job: BatchJob) -> dict:
    zip_path = Path(job.zip_path)
    next_decision_id = 0
    game_rows: list[dict] = []
    decision_rows: list[dict] = []

    with zipfile.ZipFile(zip_path, "r") as archive:
        for inner_file_name in job.member_names:
            member = GameArchiveMember(
                year=job.year,
                zip_path=zip_path,
                zip_rel_path=job.zip_rel_path,
                inner_file_name=inner_file_name,
            )
            game_row, decisions, next_decision_id = build_index_for_game(member, next_decision_id, archive=archive)
            game_rows.append(game_row)
            decision_rows.extend(decisions)

    return {
        "archive_index": job.archive_index,
        "num_archives": job.num_archives,
        "zip_rel_path": job.zip_rel_path,
        "archive_total_games": job.archive_total_games,
        "archive_batch_end": job.archive_batch_end,
        "game_rows": game_rows,
        "decision_rows": decision_rows,
    }


def iter_batch_jobs(
    archive_specs: list[tuple[Path, int, list[str]]],
    batch_size: int,
) -> list[BatchJob]:
    jobs: list[BatchJob] = []
    batch_size = max(1, batch_size)
    num_archives = len(archive_specs)
    for archive_index, (zip_path, year, member_names) in enumerate(archive_specs, start=1):
        archive_total_games = len(member_names)
        for batch_start in range(0, archive_total_games, batch_size):
            batch_member_names = member_names[batch_start : batch_start + batch_size]
            jobs.append(
                BatchJob(
                    archive_index=archive_index,
                    num_archives=num_archives,
                    zip_path=str(zip_path),
                    zip_rel_path=zip_path.name,
                    year=year,
                    member_names=batch_member_names,
                    archive_total_games=archive_total_games,
                    archive_batch_end=batch_start + len(batch_member_names),
                )
            )
    return jobs


def rebase_decision_rows(decision_rows: list[dict], start_decision_id: int) -> int:
    for row in decision_rows:
        row["decision_id"] += start_decision_id
    return start_decision_id + len(decision_rows)


def write_index(index_root: str | Path, game_rows: list[dict], decision_rows: list[dict], manifest: dict) -> None:
    root = ensure_dir(index_root)
    games_path = root / "games.parquet"
    decisions_root = ensure_dir(root / "decisions")

    games_table = pa.Table.from_pandas(pd.DataFrame(game_rows), preserve_index=False)
    pq.write_table(games_table, games_path)

    decisions_table = pa.Table.from_pandas(pd.DataFrame(decision_rows), preserve_index=False)
    ds.write_dataset(
        data=decisions_table,
        base_dir=decisions_root,
        format="parquet",
        partitioning=["year"],
        existing_data_behavior="delete_matching",
    )

    (root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def prepare_output_root(index_root: str | Path) -> Path:
    root = Path(index_root)
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(
            f"Output index root already exists and is not empty: {root}. Remove it first or choose a new path."
        )
    root.mkdir(parents=True, exist_ok=True)
    (root / "decisions").mkdir(parents=True, exist_ok=True)
    return root


def write_manifest(root: Path, manifest: dict) -> None:
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def append_decision_rows(decisions_root: Path, decision_rows: list[dict], chunk_index: int) -> None:
    if not decision_rows:
        return
    decision_table = pa.Table.from_pandas(pd.DataFrame(decision_rows), preserve_index=False)
    ds.write_dataset(
        data=decision_table,
        base_dir=decisions_root,
        format="parquet",
        partitioning=["year"],
        basename_template=f"part-{chunk_index:06d}-{{i}}.parquet",
        existing_data_behavior="overwrite_or_ignore",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a lightweight MJAI decision index")
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--years", nargs="*", type=int, default=None)
    parser.add_argument("--out", required=True)
    parser.add_argument("--max_games", type=int, default=None)
    parser.add_argument("--progress_every", type=int, default=100)
    parser.add_argument("--flush_every", type=int, default=3000)
    parser.add_argument("--num_workers", type=int, default=1)
    parser.add_argument("--worker_batch_games", type=int, default=128)
    parser.add_argument("--log_level", default="INFO")
    args = parser.parse_args()

    configure_logging(args.log_level)

    archive_specs: list[tuple[Path, int, list[str]]] = []
    remaining = args.max_games
    for zip_path in discover_year_archives(args.data_dir, years=args.years):
        year = int(zip_path.stem)
        member_names = list_archive_game_members(zip_path)
        if remaining is not None:
            if remaining <= 0:
                break
            member_names = member_names[:remaining]
            remaining -= len(member_names)
        archive_specs.append((zip_path, year, member_names))

    total_planned_games = sum(len(member_names) for _, _, member_names in archive_specs)
    LOGGER.info(
        "Planned indexing workload: %s games across %s archives (flush_every=%s)",
        total_planned_games,
        len(archive_specs),
        args.flush_every,
    )

    root = prepare_output_root(args.out)
    decisions_root = root / "decisions"
    games_path = root / "games.parquet"

    manifest = {
        "data_dir": args.data_dir,
        "years": args.years,
        "max_games": args.max_games,
        "flush_every": args.flush_every,
        "num_workers": args.num_workers,
        "worker_batch_games": args.worker_batch_games,
        "num_games": 0,
        "num_decisions": 0,
        "chunks_written": 0,
        "completed": False,
    }
    write_manifest(root, manifest)

    game_buffer: list[dict] = []
    decision_buffer: list[dict] = []
    next_decision_id = 0
    processed_games = 0
    written_games = 0
    written_decisions = 0
    chunk_index = 0
    build_start = time.perf_counter()
    games_writer: pq.ParquetWriter | None = None

    def flush_buffers(reason: str) -> None:
        nonlocal game_buffer, decision_buffer, games_writer, chunk_index, written_games, written_decisions, manifest
        if not game_buffer:
            return

        chunk_index += 1
        game_table = pa.Table.from_pandas(pd.DataFrame(game_buffer), preserve_index=False)
        if games_writer is None:
            games_writer = pq.ParquetWriter(games_path, game_table.schema)
        games_writer.write_table(game_table)
        append_decision_rows(decisions_root=decisions_root, decision_rows=decision_buffer, chunk_index=chunk_index)

        written_games += len(game_buffer)
        written_decisions += len(decision_buffer)
        manifest = {
            **manifest,
            "num_games": written_games,
            "num_decisions": written_decisions,
            "chunks_written": chunk_index,
        }
        write_manifest(root, manifest)
        LOGGER.info(
            "Flushed chunk=%s reason=%s games=%s decisions=%s cumulative_games=%s cumulative_decisions=%s",
            chunk_index,
            reason,
            len(game_buffer),
            len(decision_buffer),
            written_games,
            written_decisions,
        )
        game_buffer = []
        decision_buffer = []

    interrupted = False
    last_logged_games = 0

    def log_progress(
        *,
        archive_name: str,
        archive_processed_games: int,
        archive_total_games: int,
        archive_start_time: float,
    ) -> None:
        total_elapsed = time.perf_counter() - build_start
        archive_elapsed = time.perf_counter() - archive_start_time
        total_rate = processed_games / max(total_elapsed, 1.0e-6)
        archive_rate = archive_processed_games / max(archive_elapsed, 1.0e-6)
        total_pct = (100.0 * processed_games / total_planned_games) if total_planned_games else 0.0
        archive_pct = (100.0 * archive_processed_games / archive_total_games) if archive_total_games else 0.0
        buffered_decisions = written_decisions + len(decision_buffer)
        LOGGER.info(
            "Progress total=%s/%s (%.2f%%) archive=%s %s/%s (%.2f%%) decisions=%s total_rate=%.1f games/s archive_rate=%.1f games/s",
            processed_games,
            total_planned_games,
            total_pct,
            archive_name,
            archive_processed_games,
            archive_total_games,
            archive_pct,
            buffered_decisions,
            total_rate,
            archive_rate,
        )

    try:
        if args.num_workers <= 1:
            for archive_index, (zip_path, year, member_names) in enumerate(archive_specs, start=1):
                if not member_names:
                    continue
                LOGGER.info(
                    "Processing archive %s/%s: %s (%s planned games)",
                    archive_index,
                    len(archive_specs),
                    zip_path.name,
                    len(member_names),
                )
                archive_start = time.perf_counter()
                with zipfile.ZipFile(zip_path, "r") as archive:
                    for local_index, inner_file_name in enumerate(member_names, start=1):
                        member = GameArchiveMember(
                            year=year,
                            zip_path=zip_path,
                            zip_rel_path=zip_path.name,
                            inner_file_name=inner_file_name,
                        )
                        game_row, decisions, next_decision_id = build_index_for_game(member, next_decision_id, archive=archive)
                        game_buffer.append(game_row)
                        decision_buffer.extend(decisions)
                        processed_games += 1

                        if len(game_buffer) >= args.flush_every:
                            flush_buffers(reason="flush_every")

                        should_log = (
                            processed_games == 1
                            or processed_games - last_logged_games >= args.progress_every
                            or local_index == len(member_names)
                        )
                        if should_log:
                            last_logged_games = processed_games
                            log_progress(
                                archive_name=zip_path.name,
                                archive_processed_games=local_index,
                                archive_total_games=len(member_names),
                                archive_start_time=archive_start,
                            )
        else:
            batch_jobs = iter_batch_jobs(archive_specs, args.worker_batch_games)
            LOGGER.info(
                "Using multiprocessing: workers=%s batch_games=%s total_batches=%s",
                args.num_workers,
                args.worker_batch_games,
                len(batch_jobs),
            )
            current_archive_index = None
            current_archive_name = ""
            current_archive_total_games = 0
            archive_start = time.perf_counter()
            with ProcessPoolExecutor(max_workers=args.num_workers) as executor:
                for result in executor.map(build_index_for_batch, batch_jobs, chunksize=1):
                    archive_index = int(result["archive_index"])
                    archive_name = result["zip_rel_path"]
                    archive_total_games = int(result["archive_total_games"])
                    archive_batch_end = int(result["archive_batch_end"])
                    if current_archive_index != archive_index:
                        current_archive_index = archive_index
                        current_archive_name = archive_name
                        current_archive_total_games = archive_total_games
                        archive_start = time.perf_counter()
                        LOGGER.info(
                            "Processing archive %s/%s: %s (%s planned games)",
                            archive_index,
                            len(archive_specs),
                            archive_name,
                            archive_total_games,
                        )

                    decision_rows = result["decision_rows"]
                    next_decision_id = rebase_decision_rows(decision_rows, next_decision_id)
                    game_rows = result["game_rows"]
                    game_buffer.extend(game_rows)
                    decision_buffer.extend(decision_rows)
                    processed_games += len(game_rows)

                    if len(game_buffer) >= args.flush_every:
                        flush_buffers(reason="flush_every")

                    should_log = (
                        processed_games == len(game_rows)
                        or processed_games - last_logged_games >= args.progress_every
                        or archive_batch_end == current_archive_total_games
                    )
                    if should_log:
                        last_logged_games = processed_games
                        log_progress(
                            archive_name=current_archive_name,
                            archive_processed_games=archive_batch_end,
                            archive_total_games=current_archive_total_games,
                            archive_start_time=archive_start,
                        )
    except KeyboardInterrupt:
        interrupted = True
        LOGGER.warning("Interrupted by user. Flushing current buffered rows before exit.")
        flush_buffers(reason="interrupt")
        manifest = {**manifest, "completed": False, "interrupted": True}
        write_manifest(root, manifest)
    else:
        flush_buffers(reason="final")
        manifest = {
            **manifest,
            "num_games": written_games,
            "num_decisions": written_decisions,
            "completed": True,
        }
        write_manifest(root, manifest)
        LOGGER.info("Wrote index root %s with %s games and %s decisions", args.out, written_games, written_decisions)
    finally:
        if games_writer is not None:
            games_writer.close()

    if interrupted:
        raise SystemExit(130)


if __name__ == "__main__":
    main()
