from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .calibrated_tournament import (
    CalibrationMargins,
    CalibratedSelfPlayService,
    parse_calibrate_participants,
    run_calibrated_tournament,
)
from .tournament import GAME_MODE_BY_NAME
from .utils import LOGGER, configure_logging


DEFAULT_CANDIDATES = [
    ("baseline", CalibrationMargins(0.0, 0.0, 0.0, 0.0)),
    ("light", CalibrationMargins(0.5, 0.3, 1.0, 0.3)),
    ("medium", CalibrationMargins(1.0, 0.5, 1.5, 0.5)),
    ("heavy", CalibrationMargins(1.5, 1.0, 2.0, 0.8)),
    ("anti_kan_riichi", CalibrationMargins(1.0, 0.5, 2.0, 1.0)),
]


@dataclass(frozen=True)
class CalibrationCandidate:
    name: str
    margins: CalibrationMargins

    def as_dict(self) -> dict[str, Any]:
        return {"name": self.name, "margins": self.margins.as_dict()}


def parse_candidate(value: str, index: int = 0) -> CalibrationCandidate:
    name = f"candidate_{index:02d}"
    spec = value.strip()
    if ":" in spec:
        name_part, spec = spec.split(":", 1)
        if name_part.strip():
            name = name_part.strip()

    fields: dict[str, float] = {}
    positional: list[float] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "=" in part:
            key, raw = part.split("=", 1)
            key = key.strip().lower()
            if key == "reach":
                key = "riichi"
            if key not in {"chi", "pon", "kan", "riichi"}:
                raise ValueError(f"Unsupported candidate field: {key}")
            fields[key] = float(raw)
        else:
            positional.append(float(part))

    if positional:
        if fields:
            raise ValueError("Use either positional margins or key=value margins, not both")
        if len(positional) != 4:
            raise ValueError("Positional candidate format must be chi,pon,kan,riichi")
        fields = {
            "chi": positional[0],
            "pon": positional[1],
            "kan": positional[2],
            "riichi": positional[3],
        }

    return CalibrationCandidate(
        name=name,
        margins=CalibrationMargins(
            chi=fields.get("chi", 0.0),
            pon=fields.get("pon", 0.0),
            kan=fields.get("kan", 0.0),
            riichi=fields.get("riichi", 0.0),
        ),
    )


def default_candidates() -> list[CalibrationCandidate]:
    return [CalibrationCandidate(name=name, margins=margins) for name, margins in DEFAULT_CANDIDATES]


def primary_result(summary: dict[str, Any], participant_index: int = 0) -> dict[str, Any]:
    return summary["participant_results"][participant_index]


def objective_from_result(result: dict[str, Any], last_weight: float, top2_weight: float) -> float:
    return float(result["avg_rank"]) + last_weight * float(result["last_rate"]) - top2_weight * float(result["top2_rate"])


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Search inference calibration margins with repeated tournaments")
    parser.add_argument("--east", required=True, help="Agent for East input slot")
    parser.add_argument("--south", required=True, help="Agent for South input slot")
    parser.add_argument("--west", required=True, help="Agent for West input slot")
    parser.add_argument("--north", required=True, help="Agent for North input slot")
    parser.add_argument("--matches", type=int, default=20, help="Matches per candidate")
    parser.add_argument("--seed_base", type=int, default=0)
    parser.add_argument("--game_mode", choices=sorted(GAME_MODE_BY_NAME.keys()), default="hanchan")
    parser.add_argument("--report_every", type=int, default=0)
    parser.add_argument("--rotate_seats", action="store_true")
    parser.add_argument("--no_progress_bar", action="store_true")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--calibrate", nargs="+", default=["east"], help="Input slots to calibrate: east/south/west/north/all")
    parser.add_argument(
        "--candidate",
        action="append",
        default=None,
        help="Candidate margin spec. Examples: name:chi=1,pon=0.5,kan=2,riichi=0.5 or name:1,0.5,2,0.5",
    )
    parser.add_argument("--last_weight", type=float, default=0.8)
    parser.add_argument("--top2_weight", type=float, default=0.2)
    parser.add_argument("--objective_participant", default="east", help="Participant to score for objective; default east/primary")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--csv", type=Path, default=None)
    parser.add_argument("--log_level", default="INFO")
    return parser


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "name",
        "chi",
        "pon",
        "kan",
        "riichi",
        "objective",
        "avg_rank",
        "avg_score",
        "top1_rate",
        "top2_rate",
        "last_rate",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            margins = row["candidate"]["margins"]
            result = row["primary_result"]
            writer.writerow(
                {
                    "name": row["candidate"]["name"],
                    "chi": margins["chi"],
                    "pon": margins["pon"],
                    "kan": margins["kan"],
                    "riichi": margins["riichi"],
                    "objective": row["objective"],
                    "avg_rank": result["avg_rank"],
                    "avg_score": result["avg_score"],
                    "top1_rate": result["top1_rate"],
                    "top2_rate": result["top2_rate"],
                    "last_rate": result["last_rate"],
                }
            )


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    configure_logging(args.log_level)

    candidates = (
        [parse_candidate(value, index=i) for i, value in enumerate(args.candidate)]
        if args.candidate
        else default_candidates()
    )
    calibrated_participants = parse_calibrate_participants(args.calibrate)
    objective_participants = parse_calibrate_participants([args.objective_participant])
    if len(objective_participants) != 1:
        parser.error("--objective_participant must resolve to exactly one input slot")
    objective_participant = next(iter(objective_participants))

    repo_root = Path(__file__).resolve().parents[1]
    players = [args.east, args.south, args.west, args.north]
    rows: list[dict[str, Any]] = []

    for idx, candidate in enumerate(candidates, start=1):
        LOGGER.info("Running calibration candidate %s/%s: %s %s", idx, len(candidates), candidate.name, candidate.margins.as_dict())
        service = CalibratedSelfPlayService(
            repo_root=repo_root,
            max_saved_simulations=1,
            device=args.device,
            margins=candidate.margins,
        )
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
        result = primary_result(summary, participant_index=objective_participant)
        objective = objective_from_result(result, last_weight=args.last_weight, top2_weight=args.top2_weight)
        rows.append(
            {
                "candidate": candidate.as_dict(),
                "objective": objective,
                "objective_participant": result["input_slot"],
                "primary_result": result,
                "summary": summary,
            }
        )
        LOGGER.info(
            "Candidate %s objective=%.4f avg_rank=%.3f top2=%.3f last=%.3f",
            candidate.name,
            objective,
            result["avg_rank"],
            result["top2_rate"],
            result["last_rate"],
        )

    rows.sort(key=lambda row: row["objective"])
    payload = {
        "matches_per_candidate": args.matches,
        "players": players,
        "calibrated_participants": sorted(args.calibrate),
        "objective": {
            "participant": rows[0]["objective_participant"] if rows else None,
            "formula": "avg_rank + last_weight * last_rate - top2_weight * top2_rate",
            "last_weight": args.last_weight,
            "top2_weight": args.top2_weight,
        },
        "results": rows,
    }

    text = json.dumps(payload, ensure_ascii=False, indent=2)
    print(text)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    if args.csv is not None:
        write_csv(args.csv, rows)


if __name__ == "__main__":
    main()
