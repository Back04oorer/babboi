from __future__ import annotations

import random
import zipfile
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import pyarrow.dataset as ds
from riichienv import RiichiEnv
from torch.utils.data import IterableDataset, get_worker_info

from .actions import IGNORE_INDEX, build_legal_action_mask
from .features import FEATURE_SPEC, encode_model_inputs
from .mjai_io import load_game_events
from .state import VisibleState
from .utils import LOGGER, LRUCache


GAME_COLUMNS = [
    "game_id",
    "year",
    "zip_rel_path",
    "inner_file_name",
    "num_events",
    "num_kyoku",
    "num_decisions",
]

DECISION_COLUMNS = [
    "decision_id",
    "game_id",
    "trigger_event_index",
    "player_id",
    "label_action_type",
    "label_discard_tile",
    "label_call_detail",
]


@dataclass(frozen=True)
class IndexBundle:
    games: pd.DataFrame
    decisions: pd.DataFrame


def load_index_bundle(
    index_root: str | Path,
    years: list[int] | None = None,
    max_games: int | None = None,
) -> IndexBundle:
    root = Path(index_root)
    games = pd.read_parquet(root / "games.parquet", columns=GAME_COLUMNS)
    if years:
        games = games[games["year"].isin(years)].copy()
    games = games.sort_values(["year", "game_id"]).reset_index(drop=True)
    if max_games is not None:
        games = games.head(max_games).copy()

    decision_dataset = ds.dataset(root / "decisions", format="parquet", partitioning=["year"])
    filter_expr = None
    if years:
        filter_expr = ds.field("year").isin(years)
    game_ids = games["game_id"].tolist()
    if game_ids:
        game_filter = ds.field("game_id").isin(game_ids)
        filter_expr = game_filter if filter_expr is None else (filter_expr & game_filter)
    decision_table = decision_dataset.to_table(filter=filter_expr, columns=DECISION_COLUMNS)
    decisions = decision_table.to_pandas()
    decisions = decisions.sort_values(["game_id", "trigger_event_index", "player_id"]).reset_index(drop=True)

    games = games[games["game_id"].isin(decisions["game_id"].unique())].copy().reset_index(drop=True)
    return IndexBundle(games=games, decisions=decisions)


class ArchiveGameCache:
    def __init__(self, data_dir: str | Path, capacity: int = 128) -> None:
        self.data_dir = Path(data_dir)
        self.game_cache = LRUCache(capacity)
        self.archive_handles: dict[str, zipfile.ZipFile] = {}

    def _get_archive(self, zip_rel_path: str) -> zipfile.ZipFile:
        archive = self.archive_handles.get(zip_rel_path)
        if archive is None:
            archive = zipfile.ZipFile(self.data_dir / zip_rel_path, "r")
            self.archive_handles[zip_rel_path] = archive
        return archive

    def load(self, zip_rel_path: str, inner_file_name: str) -> list[dict]:
        cache_key = f"{zip_rel_path}:{inner_file_name}"
        if cache_key in self.game_cache:
            return self.game_cache[cache_key]
        archive = self._get_archive(zip_rel_path)
        events = load_game_events(archive, inner_file_name)
        self.game_cache[cache_key] = events
        return events

    def close(self) -> None:
        for archive in self.archive_handles.values():
            try:
                archive.close()
            except Exception:  # pragma: no cover - defensive cleanup path
                pass
        self.archive_handles.clear()

    def __del__(self) -> None:  # pragma: no cover - best-effort cleanup
        self.close()


class MJAIIterableDataset(IterableDataset):
    def __init__(
        self,
        index_root: str | Path,
        data_dir: str | Path,
        years: list[int],
        cache_games: int = 128,
        shuffle: bool = False,
        seed: int = 7,
        max_games: int | None = None,
        outcome_rank_weights: list[float] | None = None,
    ) -> None:
        super().__init__()
        if outcome_rank_weights is not None and len(outcome_rank_weights) != 4:
            raise ValueError("outcome_rank_weights must contain exactly four values for ranks 1..4")
        self.outcome_rank_weights = [float(value) for value in outcome_rank_weights] if outcome_rank_weights is not None else None
        bundle = load_index_bundle(index_root=index_root, years=years, max_games=max_games)
        self.games = bundle.games
        self.decisions = bundle.decisions
        self.data_dir = Path(data_dir)
        self.cache_games = cache_games
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0
        self.feature_dim = FEATURE_SPEC.feature_dim
        self._archive_cache: ArchiveGameCache | None = None

        self.games_by_id = self.games.set_index("game_id").to_dict("index")
        self.group_indices = {
            game_id: frame.index.to_list()
            for game_id, frame in self.decisions.groupby("game_id", sort=True)
        }
        self.game_ids = list(self.group_indices.keys())

    def __len__(self) -> int:
        return len(self.decisions)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def _get_archive_cache(self) -> ArchiveGameCache:
        if self._archive_cache is None:
            self._archive_cache = ArchiveGameCache(data_dir=self.data_dir, capacity=self.cache_games)
        return self._archive_cache

    def __iter__(self):
        worker_info = get_worker_info()
        worker_id = worker_info.id if worker_info is not None else 0
        num_workers = worker_info.num_workers if worker_info is not None else 1

        game_ids = list(self.game_ids)
        if self.shuffle:
            rng = random.Random(self.seed + self.epoch)
            rng.shuffle(game_ids)
        game_ids = game_ids[worker_id::num_workers]

        cache = self._get_archive_cache()
        for game_id in game_ids:
            game_row = self.games_by_id[game_id]
            events = cache.load(game_row["zip_rel_path"], game_row["inner_file_name"])
            decision_frame = self.decisions.loc[self.group_indices[game_id]]
            yield from self._iter_game_samples(game_id, events, decision_frame)

    def _iter_game_samples(self, game_id: str, events: list[dict], decision_frame: pd.DataFrame):
        env = RiichiEnv()
        visible_states = [VisibleState(player_id=i) for i in range(4)]
        trigger_event_indices = decision_frame["trigger_event_index"].to_numpy(dtype="int32", copy=False)
        player_ids = decision_frame["player_id"].to_numpy(dtype="int8", copy=False)
        action_type_targets = decision_frame["label_action_type"].to_numpy(dtype="int8", copy=False)
        discard_targets = decision_frame["label_discard_tile"].to_numpy(dtype="int16", copy=False)
        call_detail_targets = decision_frame["label_call_detail"].to_numpy(dtype="int8", copy=False)
        decision_ids = decision_frame["decision_id"].to_numpy(dtype="int64", copy=False)
        game_ids = decision_frame["game_id"].to_numpy(copy=False)
        num_decisions = len(decision_frame)
        pointer = 0
        samples = []

        for event_index, event in enumerate(events):
            try:
                env.apply_event(event)
            except Exception as exc:  # pragma: no cover - data anomaly path
                LOGGER.warning("Dataset replay skipped invalid game event at game=%s event_index=%s: %s", game_id, event_index, exc)
                return
            try:
                for state in visible_states:
                    state.apply_event(event)
            except Exception as exc:  # pragma: no cover - data anomaly path
                LOGGER.warning(
                    "Dataset replay skipped game due to visible-state error at game=%s event_index=%s event=%s: %s",
                    game_id,
                    event_index,
                    event,
                    exc,
                )
                return

            while pointer < num_decisions and trigger_event_indices[pointer] == event_index:
                row_index = pointer
                pointer += 1
                player_id = int(player_ids[row_index])
                observation = env.get_observation(player_id)
                legal_mask = build_legal_action_mask(observation)
                action_type_target = int(action_type_targets[row_index])
                if not bool(legal_mask.action_type[action_type_target]):
                    LOGGER.warning(
                        "Skipping sample with illegal action target: game=%s decision=%s player=%s action_type=%s",
                        game_ids[row_index],
                        decision_ids[row_index],
                        player_id,
                        action_type_target,
                    )
                    continue
                discard_target = int(discard_targets[row_index])
                if discard_target >= 0 and not bool(legal_mask.discard_tile[discard_target]):
                    discard_target = IGNORE_INDEX
                call_detail_target = int(call_detail_targets[row_index])
                if call_detail_target >= 0 and not bool(legal_mask.call_detail[call_detail_target]):
                    call_detail_target = IGNORE_INDEX
                model_inputs = encode_model_inputs(visible_states[player_id])
                sample = {
                    **model_inputs,
                    "action_type_target": action_type_target,
                    "discard_target": discard_target,
                    "call_detail_target": call_detail_target,
                    "action_type_mask": legal_mask.action_type.astype("bool"),
                    "discard_mask": legal_mask.discard_tile.astype("bool"),
                    "call_detail_mask": legal_mask.call_detail.astype("bool"),
                    "player_id": player_id,
                    "game_id": game_ids[row_index],
                    "decision_id": int(decision_ids[row_index]),
                }
                if self.outcome_rank_weights is not None:
                    sample["sample_weight"] = 1.0
                samples.append(sample)

        if self.outcome_rank_weights is None:
            yield from samples
            return

        try:
            final_ranks = list(env.ranks())
        except Exception as exc:  # pragma: no cover - defensive anomaly path
            LOGGER.warning("Dataset replay skipped outcome weights due to rank error at game=%s: %s", game_id, exc)
            final_ranks = [0, 0, 0, 0]

        for sample in samples:
            player_id = int(sample["player_id"])
            rank = int(final_ranks[player_id]) if 0 <= player_id < len(final_ranks) else 0
            if 1 <= rank <= 4:
                sample["sample_weight"] = self.outcome_rank_weights[rank - 1]
            else:
                sample["sample_weight"] = 1.0
            yield sample
