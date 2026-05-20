from __future__ import annotations

import json
import logging
import os
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, MutableMapping, Sequence

import numpy as np

LOGGER = logging.getLogger("majiang")

TILE34 = [
    "1m",
    "2m",
    "3m",
    "4m",
    "5m",
    "6m",
    "7m",
    "8m",
    "9m",
    "1p",
    "2p",
    "3p",
    "4p",
    "5p",
    "6p",
    "7p",
    "8p",
    "9p",
    "1s",
    "2s",
    "3s",
    "4s",
    "5s",
    "6s",
    "7s",
    "8s",
    "9s",
    "E",
    "S",
    "W",
    "N",
    "P",
    "F",
    "C",
]
TILE34_TO_INDEX = {tile: idx for idx, tile in enumerate(TILE34)}
RED_FIVE_TO_OFFSET = {"5mr": 0, "5pr": 1, "5sr": 2}
KAN_EVENT_TYPES = {"daiminkan", "ankan", "kakan"}
CALL_EVENT_TYPES = {"chi", "pon", "daiminkan", "ankan", "kakan"}
ROUND_TERMINAL_EVENT_TYPES = {"hora", "ryukyoku", "end_kyoku", "end_game"}


@dataclass(frozen=True)
class TileEncoding:
    tile34: int
    is_red: bool
    red_offset: int | None = None


def configure_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


def ensure_dir(path: str | os.PathLike[str]) -> Path:
    path_obj = Path(path)
    path_obj.mkdir(parents=True, exist_ok=True)
    return path_obj


def json_dumps(data: dict) -> str:
    return json.dumps(data, ensure_ascii=True, separators=(",", ":"))


def tile_to_encoding(tile: str) -> TileEncoding:
    if tile in RED_FIVE_TO_OFFSET:
        base = tile[:2]
        return TileEncoding(tile34=TILE34_TO_INDEX[base], is_red=True, red_offset=RED_FIVE_TO_OFFSET[tile])
    return TileEncoding(tile34=TILE34_TO_INDEX[tile], is_red=False, red_offset=None)


def tile_to_34(tile: str) -> int:
    return tile_to_encoding(tile).tile34


def tiles_to_34_counts(tiles: Sequence[str]) -> np.ndarray:
    counts = np.zeros(34, dtype=np.int16)
    for tile in tiles:
        counts[tile_to_34(tile)] += 1
    return counts


def add_tile_counts(target: np.ndarray, tiles: Sequence[str], value: int = 1) -> None:
    for tile in tiles:
        target[tile_to_34(tile)] += value


def add_red_counts(target: np.ndarray, tiles: Sequence[str], value: int = 1) -> None:
    for tile in tiles:
        encoding = tile_to_encoding(tile)
        if encoding.is_red and encoding.red_offset is not None:
            target[encoding.red_offset] += value


def remove_tile_from_counts(target: np.ndarray, tile: str, value: int = 1) -> None:
    index = tile_to_34(tile)
    target[index] -= value
    if target[index] < 0:
        raise ValueError(f"Negative tile count for {tile}")


def remove_red_from_counts(target: np.ndarray, tile: str, value: int = 1) -> None:
    encoding = tile_to_encoding(tile)
    if encoding.is_red and encoding.red_offset is not None:
        target[encoding.red_offset] -= value
        if target[encoding.red_offset] < 0:
            raise ValueError(f"Negative red tile count for {tile}")


def meld_tiles_from_event(event: dict) -> list[str]:
    meld_tiles: list[str] = []
    if "pai" in event and event["type"] in {"chi", "pon", "daiminkan", "kakan"}:
        meld_tiles.append(event["pai"])
    meld_tiles.extend(event.get("consumed", []) or [])
    return meld_tiles


def seat_wind_index(oya: int, player_id: int) -> int:
    return (player_id - oya) % 4


def round_wind_index(round_wind: str) -> int:
    mapping = {"E": 0, "S": 1, "W": 2, "N": 3}
    return mapping[round_wind]


def stable_game_id(year: int, zip_rel_path: str, inner_file_name: str) -> str:
    return f"{year}:{zip_rel_path}:{inner_file_name}"


def chunked(items: Sequence, chunk_size: int) -> Iterator[Sequence]:
    for start in range(0, len(items), chunk_size):
        yield items[start : start + chunk_size]


class LRUCache(MutableMapping[str, object]):
    def __init__(self, capacity: int) -> None:
        self.capacity = max(1, capacity)
        self._items: OrderedDict[str, object] = OrderedDict()

    def __getitem__(self, key: str) -> object:
        value = self._items.pop(key)
        self._items[key] = value
        return value

    def __setitem__(self, key: str, value: object) -> None:
        if key in self._items:
            self._items.pop(key)
        self._items[key] = value
        if len(self._items) > self.capacity:
            self._items.popitem(last=False)

    def __delitem__(self, key: str) -> None:
        del self._items[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._items)

    def __len__(self) -> int:
        return len(self._items)


def parse_years(values: Iterable[str | int] | None) -> list[int]:
    if values is None:
        return []
    return [int(value) for value in values]


def count_parameters(model) -> int:
    return sum(param.numel() for param in model.parameters())
