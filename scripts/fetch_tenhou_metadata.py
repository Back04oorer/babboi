#!/usr/bin/env python3
"""Fetch Tenhou player dan/rate metadata for MJAI archive members."""

from __future__ import annotations

import argparse
import csv
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path


DAN_LABELS = {
    0: "新人",
    1: "9級",
    2: "8級",
    3: "7級",
    4: "6級",
    5: "5級",
    6: "4級",
    7: "3級",
    8: "2級",
    9: "1級",
    10: "初段",
    11: "二段",
    12: "三段",
    13: "四段",
    14: "五段",
    15: "六段",
    16: "七段",
    17: "八段",
    18: "九段",
    19: "十段",
    20: "天鳳位",
}

FIELDNAMES = [
    "log_id",
    "year",
    "zip_rel_path",
    "inner_file_name",
    "name_0",
    "name_1",
    "name_2",
    "name_3",
    "dan_0",
    "dan_1",
    "dan_2",
    "dan_3",
    "dan_label_0",
    "dan_label_1",
    "dan_label_2",
    "dan_label_3",
    "rate_0",
    "rate_1",
    "rate_2",
    "rate_3",
    "sx_0",
    "sx_1",
    "sx_2",
    "sx_3",
    "min_dan",
    "avg_dan",
    "min_rate",
    "avg_rate",
    "max_rate",
]

FAILURE_FIELDNAMES = ["log_id", "year", "zip_rel_path", "inner_file_name", "error"]


@dataclass(frozen=True)
class LogTask:
    year: int
    zip_rel_path: str
    inner_file_name: str
    log_id: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_dir", type=Path, default=Path("data/raw_mjai"))
    parser.add_argument("--years", type=int, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--failures_output", type=Path, default=None)
    parser.add_argument("--rule", default="gm-00a9-0000")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=20.0)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--progress_every", type=int, default=1000)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def log_id_from_member(inner_file_name: str) -> str:
    name = Path(inner_file_name).name
    if not name.endswith(".mjson"):
        raise ValueError(f"not an mjson member: {inner_file_name}")
    return name.removesuffix(".mjson")


def iter_tasks(data_dir: Path, years: list[int], rule: str | None) -> list[LogTask]:
    tasks: list[LogTask] = []
    for year in years:
        zip_path = data_dir / f"{year}.zip"
        with zipfile.ZipFile(zip_path, "r") as archive:
            for inner_file_name in archive.namelist():
                if inner_file_name.endswith("/") or not inner_file_name.endswith(".mjson"):
                    continue
                log_id = log_id_from_member(inner_file_name)
                if rule and rule not in log_id:
                    continue
                tasks.append(
                    LogTask(
                        year=year,
                        zip_rel_path=zip_path.name,
                        inner_file_name=inner_file_name,
                        log_id=log_id,
                    )
                )
    return tasks


def read_existing_log_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    with path.open("r", newline="", encoding="utf-8") as handle:
        return {row["log_id"] for row in csv.DictReader(handle) if row.get("log_id")}


def ensure_csv_header(path: Path, fieldnames: list[str], overwrite: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if overwrite and path.exists():
        path.unlink()
    if not path.exists():
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()


def fetch_xml(log_id: str, timeout: float, retries: int) -> bytes:
    url = f"https://tenhou.net/0/log/?{urllib.parse.quote(log_id, safe='')}"
    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            request = urllib.request.Request(
                url,
                headers={"User-Agent": "majiang-metadata-fetcher/1.0"},
            )
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.read()
        except (urllib.error.URLError, TimeoutError) as exc:
            last_error = exc
            if attempt + 1 < retries:
                time.sleep(min(2.0 * (attempt + 1), 10.0))
    raise RuntimeError(f"failed to fetch {log_id}: {last_error}")


def parse_un_metadata(task: LogTask, xml_bytes: bytes) -> dict[str, str | int | float]:
    root = ET.fromstring(xml_bytes)
    un = root.find("UN")
    if un is None:
        raise ValueError("missing UN tag")

    names = [urllib.parse.unquote(un.attrib.get(f"n{i}", "")) for i in range(4)]
    dans = [int(value) for value in un.attrib["dan"].split(",")]
    rates = [float(value) for value in un.attrib["rate"].split(",")]
    sexes = un.attrib.get("sx", ",,,").split(",")
    if len(dans) != 4 or len(rates) != 4:
        raise ValueError(f"expected 4 dan/rate values, got dan={dans} rate={rates}")
    while len(sexes) < 4:
        sexes.append("")

    row: dict[str, str | int | float] = {
        "log_id": task.log_id,
        "year": task.year,
        "zip_rel_path": task.zip_rel_path,
        "inner_file_name": task.inner_file_name,
        "min_dan": min(dans),
        "avg_dan": round(sum(dans) / 4.0, 4),
        "min_rate": min(rates),
        "avg_rate": round(sum(rates) / 4.0, 4),
        "max_rate": max(rates),
    }
    for i in range(4):
        row[f"name_{i}"] = names[i]
        row[f"dan_{i}"] = dans[i]
        row[f"dan_label_{i}"] = DAN_LABELS.get(dans[i], str(dans[i]))
        row[f"rate_{i}"] = rates[i]
        row[f"sx_{i}"] = sexes[i]
    return row


def fetch_one(task: LogTask, timeout: float, retries: int) -> tuple[dict[str, str | int | float] | None, dict[str, str | int] | None]:
    try:
        xml_bytes = fetch_xml(task.log_id, timeout=timeout, retries=retries)
        return parse_un_metadata(task, xml_bytes), None
    except Exception as exc:  # noqa: BLE001 - preserve per-log failures for later retry.
        return None, {
            "log_id": task.log_id,
            "year": task.year,
            "zip_rel_path": task.zip_rel_path,
            "inner_file_name": task.inner_file_name,
            "error": repr(exc),
        }


def append_rows(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    failures_output = args.failures_output or args.output.with_name(args.output.stem + "_failures.csv")

    ensure_csv_header(args.output, FIELDNAMES, overwrite=args.overwrite)
    ensure_csv_header(failures_output, FAILURE_FIELDNAMES, overwrite=args.overwrite)

    existing = read_existing_log_ids(args.output)
    tasks = [task for task in iter_tasks(args.data_dir, args.years, args.rule) if task.log_id not in existing]
    if args.limit is not None:
        tasks = tasks[: args.limit]

    total = len(tasks)
    print(f"tasks={total} already_done={len(existing)} output={args.output}", flush=True)
    if total == 0:
        return

    completed = 0
    started_at = time.time()
    success_buffer: list[dict[str, object]] = []
    failure_buffer: list[dict[str, object]] = []

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(fetch_one, task, args.timeout, args.retries) for task in tasks]
        for future in as_completed(futures):
            row, failure = future.result()
            completed += 1
            if row is not None:
                success_buffer.append(row)
            if failure is not None:
                failure_buffer.append(failure)

            if len(success_buffer) >= 100:
                append_rows(args.output, FIELDNAMES, success_buffer)
                success_buffer.clear()
            if len(failure_buffer) >= 100:
                append_rows(failures_output, FAILURE_FIELDNAMES, failure_buffer)
                failure_buffer.clear()

            if completed % args.progress_every == 0 or completed == total:
                elapsed = time.time() - started_at
                rate = completed / max(elapsed, 1.0e-9)
                remaining = (total - completed) / max(rate, 1.0e-9)
                print(
                    f"progress={completed}/{total} rate={rate:.2f}/s eta={remaining/60:.1f}m",
                    flush=True,
                )

    append_rows(args.output, FIELDNAMES, success_buffer)
    append_rows(failures_output, FAILURE_FIELDNAMES, failure_buffer)
    print(f"done output={args.output} failures={failures_output}", flush=True)


if __name__ == "__main__":
    main()
