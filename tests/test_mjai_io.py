from __future__ import annotations

import gzip
import json
import zipfile

from src.mjai_io import load_game_events, read_mjson_member


def _write_zip_member(zip_path, inner_name: str, events: list[dict], gzip_member: bool) -> None:
    payload = "\n".join(json.dumps(event, ensure_ascii=True) for event in events).encode("utf-8")
    if gzip_member:
        payload = gzip.compress(payload)
    with zipfile.ZipFile(zip_path, "a") as archive:
        archive.writestr(inner_name, payload)


def test_can_read_zip_inner_gzip_mjson(tmp_path):
    zip_path = tmp_path / "2018.zip"
    events = [{"type": "start_game"}, {"type": "end_game"}]
    _write_zip_member(zip_path, "game_0001.mjson", events, gzip_member=True)

    mjai_text = read_mjson_member(zip_path, "game_0001.mjson")
    parsed = load_game_events(zip_path, "game_0001.mjson")

    assert "\"type\": \"start_game\"" in mjai_text
    assert parsed == events


def test_can_read_plain_mjson_member(tmp_path):
    zip_path = tmp_path / "2018.zip"
    events = [{"type": "start_game"}, {"type": "end_game"}]
    _write_zip_member(zip_path, "game_0002.mjson", events, gzip_member=False)

    parsed = load_game_events(zip_path, "game_0002.mjson")
    assert parsed == events
