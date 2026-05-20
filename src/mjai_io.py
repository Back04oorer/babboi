from __future__ import annotations

import gzip
import io
import json
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from .utils import LOGGER

try:  # pragma: no cover - optional fast-path dependency
    import orjson  # type: ignore
except ImportError:  # pragma: no cover - fallback path covered instead
    orjson = None


@dataclass(frozen=True)
class GameArchiveMember:
    year: int
    zip_path: Path
    zip_rel_path: str
    inner_file_name: str


def _json_loads(payload: str):
    if orjson is not None:
        return orjson.loads(payload)
    return json.loads(payload)


def discover_year_archives(data_dir: str | Path, years: list[int] | None = None) -> list[Path]:
    data_path = Path(data_dir)
    if years:
        candidates = [data_path / f"{year}.zip" for year in years]
    else:
        candidates = sorted(data_path.glob("*.zip"))
    archives = [path for path in candidates if path.exists()]
    missing = [str(path) for path in candidates if not path.exists()]
    if missing:
        LOGGER.warning("Missing year archives: %s", missing)
    return archives


def iter_archive_games(
    data_dir: str | Path,
    years: list[int] | None = None,
    max_games: int | None = None,
) -> Iterator[GameArchiveMember]:
    emitted = 0
    for zip_path in discover_year_archives(data_dir, years):
        year = int(zip_path.stem)
        with zipfile.ZipFile(zip_path, "r") as archive:
            for inner_file_name in sorted(archive.namelist()):
                if inner_file_name.endswith("/"):
                    continue
                if not inner_file_name.endswith(".mjson"):
                    continue
                yield GameArchiveMember(
                    year=year,
                    zip_path=zip_path,
                    zip_rel_path=zip_path.name,
                    inner_file_name=inner_file_name,
                )
                emitted += 1
                if max_games is not None and emitted >= max_games:
                    return


def list_archive_game_members(zip_path: str | Path) -> list[str]:
    zip_path = Path(zip_path)
    LOGGER.info("Opening archive %s", zip_path.name)
    with zipfile.ZipFile(zip_path, "r") as archive:
        members = [name for name in archive.namelist() if not name.endswith("/") and name.endswith(".mjson")]
    LOGGER.info("Archive %s contains %s game files", zip_path.name, len(members))
    return members


def _decode_member_bytes(raw_bytes: bytes) -> str:
    if raw_bytes[:2] == b"\x1f\x8b":
        raw_bytes = gzip.decompress(raw_bytes)
    return raw_bytes.decode("utf-8")


def read_mjson_member(zip_path: str | Path | zipfile.ZipFile, inner_file_name: str) -> str:
    if isinstance(zip_path, zipfile.ZipFile):
        raw_bytes = zip_path.read(inner_file_name)
    else:
        with zipfile.ZipFile(zip_path, "r") as archive:
            raw_bytes = archive.read(inner_file_name)
    return _decode_member_bytes(raw_bytes)


def parse_mjai_text(mjai_text: str) -> list[dict]:
    stripped = mjai_text.strip()
    if not stripped:
        return []
    if stripped[0] == "[":
        parsed = _json_loads(stripped)
        if not isinstance(parsed, list):
            raise ValueError("Expected MJAI array payload")
        return parsed

    events: list[dict] = []
    for line in io.StringIO(mjai_text):
        line = line.strip()
        if not line:
            continue
        parsed = _json_loads(line)
        if not isinstance(parsed, dict):
            raise ValueError("Expected MJAI event object")
        events.append(parsed)
    return events


def load_game_events(zip_path: str | Path | zipfile.ZipFile, inner_file_name: str) -> list[dict]:
    return parse_mjai_text(read_mjson_member(zip_path, inner_file_name))
