#!/usr/bin/env python3
"""Summarize Tenhou metadata dan distributions."""

from __future__ import annotations

import argparse
import csv
import re
from collections import Counter, defaultdict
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


YEAR_RE = re.compile(r"tenhou_metadata_(\d{4})\.csv$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata_dir", type=Path, default=Path("data/metadata"))
    parser.add_argument("--pattern", default="tenhou_metadata_*.csv")
    parser.add_argument("--output_dir", type=Path, default=Path("data/metadata/dan_stats"))
    parser.add_argument("--cutoffs", type=int, nargs="+", default=[16, 17, 18, 19, 20])
    return parser.parse_args()


def dan_label(dan: int) -> str:
    return DAN_LABELS.get(dan, str(dan))


def infer_year(path: Path) -> str:
    match = YEAR_RE.match(path.name)
    if not match:
        raise ValueError(f"cannot infer year from {path}")
    return match.group(1)


def pct(count: int, total: int) -> str:
    if total == 0:
        return "0.0000"
    return f"{count / total * 100:.4f}"


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def count_failures(metadata_dir: Path) -> dict[str, int]:
    failures: dict[str, int] = {}
    for path in sorted(metadata_dir.glob("tenhou_metadata_*_failures.csv")):
        year = path.name.removeprefix("tenhou_metadata_").removesuffix("_failures.csv")
        with path.open("r", newline="", encoding="utf-8") as handle:
            failures[year] = sum(1 for _ in csv.DictReader(handle))
    return failures


def main() -> None:
    args = parse_args()
    metadata_paths = [
        path
        for path in sorted(args.metadata_dir.glob(args.pattern))
        if not path.name.endswith("_failures.csv")
    ]
    if not metadata_paths:
        raise SystemExit(f"no metadata CSV files found in {args.metadata_dir}")

    game_counts: Counter[str] = Counter()
    player_counts: Counter[str] = Counter()
    player_dan_counts: dict[str, Counter[int]] = defaultdict(Counter)
    game_min_dan_counts: dict[str, Counter[int]] = defaultdict(Counter)
    cutoff_counts: dict[str, Counter[int]] = defaultdict(Counter)
    player_dan_sums: Counter[str] = Counter()
    min_dan_sums: Counter[str] = Counter()
    skipped_rows: Counter[str] = Counter()

    for path in metadata_paths:
        file_year = infer_year(path)
        with path.open("r", newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                year = str(row.get("year") or file_year)
                try:
                    dans = [int(row[f"dan_{seat}"]) for seat in range(4)]
                except (KeyError, TypeError, ValueError):
                    skipped_rows[year] += 1
                    continue

                min_dan = min(dans)
                game_counts[year] += 1
                game_min_dan_counts[year][min_dan] += 1
                min_dan_sums[year] += min_dan

                for dan in dans:
                    player_counts[year] += 1
                    player_dan_counts[year][dan] += 1
                    player_dan_sums[year] += dan

                for cutoff in args.cutoffs:
                    if min_dan >= cutoff:
                        cutoff_counts[year][cutoff] += 1

    years = sorted(game_counts)
    failures = count_failures(args.metadata_dir)
    all_year = "ALL"
    for year in years:
        game_counts[all_year] += game_counts[year]
        player_counts[all_year] += player_counts[year]
        player_dan_sums[all_year] += player_dan_sums[year]
        min_dan_sums[all_year] += min_dan_sums[year]
        skipped_rows[all_year] += skipped_rows[year]
        for dan, count in player_dan_counts[year].items():
            player_dan_counts[all_year][dan] += count
        for dan, count in game_min_dan_counts[year].items():
            game_min_dan_counts[all_year][dan] += count
        for cutoff, count in cutoff_counts[year].items():
            cutoff_counts[all_year][cutoff] += count
    failures[all_year] = sum(failures.get(year, 0) for year in years)

    output_years = years + [all_year]

    summary_rows: list[dict[str, object]] = []
    for year in output_years:
        games = game_counts[year]
        players = player_counts[year]
        summary_rows.append(
            {
                "year": year,
                "successful_games": games,
                "failed_games": failures.get(year, 0),
                "skipped_rows": skipped_rows[year],
                "player_records": players,
                "avg_player_dan": f"{player_dan_sums[year] / players:.4f}" if players else "",
                "avg_game_min_dan": f"{min_dan_sums[year] / games:.4f}" if games else "",
            }
        )

    player_rows: list[dict[str, object]] = []
    for year in output_years:
        total = player_counts[year]
        for dan in sorted(player_dan_counts[year]):
            count = player_dan_counts[year][dan]
            player_rows.append(
                {
                    "year": year,
                    "dan": dan,
                    "dan_label": dan_label(dan),
                    "player_count": count,
                    "player_pct": pct(count, total),
                }
            )

    min_rows: list[dict[str, object]] = []
    for year in output_years:
        total = game_counts[year]
        for dan in sorted(game_min_dan_counts[year]):
            count = game_min_dan_counts[year][dan]
            min_rows.append(
                {
                    "year": year,
                    "min_dan": dan,
                    "min_dan_label": dan_label(dan),
                    "game_count": count,
                    "game_pct": pct(count, total),
                }
            )

    cutoff_rows: list[dict[str, object]] = []
    for year in output_years:
        total = game_counts[year]
        for cutoff in args.cutoffs:
            count = cutoff_counts[year][cutoff]
            cutoff_rows.append(
                {
                    "year": year,
                    "min_dan_at_least": cutoff,
                    "min_dan_label": dan_label(cutoff),
                    "game_count": count,
                    "game_pct": pct(count, total),
                }
            )

    write_csv(
        args.output_dir / "year_summary.csv",
        [
            "year",
            "successful_games",
            "failed_games",
            "skipped_rows",
            "player_records",
            "avg_player_dan",
            "avg_game_min_dan",
        ],
        summary_rows,
    )
    write_csv(
        args.output_dir / "player_dan_distribution.csv",
        ["year", "dan", "dan_label", "player_count", "player_pct"],
        player_rows,
    )
    write_csv(
        args.output_dir / "game_min_dan_distribution.csv",
        ["year", "min_dan", "min_dan_label", "game_count", "game_pct"],
        min_rows,
    )
    write_csv(
        args.output_dir / "game_min_dan_cutoffs.csv",
        ["year", "min_dan_at_least", "min_dan_label", "game_count", "game_pct"],
        cutoff_rows,
    )

    markdown_lines = [
        "# Dan Statistics",
        "",
        "## Year Summary",
        "",
        "| year | successful_games | failed_games | player_records | avg_player_dan | avg_game_min_dan |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in summary_rows:
        markdown_lines.append(
            "| {year} | {successful_games} | {failed_games} | {player_records} | {avg_player_dan} | {avg_game_min_dan} |".format(
                **row
            )
        )

    markdown_lines.extend(
        [
            "",
            "## Player Dan Distribution",
            "",
            "| year | dan | label | players | pct |",
            "|---|---:|---|---:|---:|",
        ]
    )
    for row in player_rows:
        markdown_lines.append(
            "| {year} | {dan} | {dan_label} | {player_count} | {player_pct}% |".format(**row)
        )

    markdown_lines.extend(
        [
            "",
            "## Game Count By Minimum Dan",
            "",
            "| year | min_dan | label | games | pct |",
            "|---|---:|---|---:|---:|",
        ]
    )
    for row in min_rows:
        markdown_lines.append(
            "| {year} | {min_dan} | {min_dan_label} | {game_count} | {game_pct}% |".format(**row)
        )

    markdown_lines.extend(
        [
            "",
            "## Game Count By Minimum Dan Cutoff",
            "",
            "| year | all_players_at_least | label | games | pct |",
            "|---|---:|---|---:|---:|",
        ]
    )
    for row in cutoff_rows:
        markdown_lines.append(
            "| {year} | {min_dan_at_least} | {min_dan_label} | {game_count} | {game_pct}% |".format(
                **row
            )
        )

    summary_path = args.output_dir / "dan_summary.md"
    summary_path.write_text("\n".join(markdown_lines) + "\n", encoding="utf-8")

    print(f"wrote {args.output_dir / 'year_summary.csv'}")
    print(f"wrote {args.output_dir / 'player_dan_distribution.csv'}")
    print(f"wrote {args.output_dir / 'game_min_dan_distribution.csv'}")
    print(f"wrote {args.output_dir / 'game_min_dan_cutoffs.csv'}")
    print(f"wrote {summary_path}")


if __name__ == "__main__":
    main()
