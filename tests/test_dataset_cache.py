from __future__ import annotations

import json
import zipfile
from pathlib import Path

from src.dataset import ArchiveGameCache


def test_archive_game_cache_reuses_archive_handle(tmp_path: Path):
    archive_path = tmp_path / "2022.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("game_a.mjson", json.dumps([{"type": "start_game"}]))
        archive.writestr("game_b.mjson", json.dumps([{"type": "end_game"}]))

    cache = ArchiveGameCache(data_dir=tmp_path, capacity=2)
    first = cache.load("2022.zip", "game_a.mjson")
    second = cache.load("2022.zip", "game_b.mjson")
    first_again = cache.load("2022.zip", "game_a.mjson")

    assert len(cache.archive_handles) == 1
    assert first == [{"type": "start_game"}]
    assert second == [{"type": "end_game"}]
    assert first_again is first
