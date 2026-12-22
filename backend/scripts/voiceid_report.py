"""Voice ID measurement report: do genuine and impostor scores separate?

Usage (on Mindforge):
  uv run python scripts/voiceid_report.py --database-url postgresql:///friday \
      --label "Rick=2026-12-23T19:00/2026-12-23T19:20" --label "Carrie=2026-12-23T19:20/2026-12-23T19:40"

Times are ISO; a time without a zone is the machine's local time. Only rows with
reason "scored" count. Percentiles use numpy's default (linear interpolation).
"""
import argparse
import math
import sys
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np

YOU = "you"


@dataclass
class ScoreRow:
    at: datetime
    mic: str
    scores: dict[int, float]


@dataclass
class Label:
    name: str
    person_id: int
    start: datetime
    end: datetime


@dataclass
class MicStats:
    turns: int
    genuine_min: float
    genuine_p5: float
    genuine_median: float


@dataclass
class LabelReport:
    name: str
    turns: int = 0
    genuine_min: float | None = None
    genuine_p5: float | None = None
    genuine_median: float | None = None
    impostor_max: float | None = None
    impostor_p95: float | None = None
    per_mic: dict[str, MicStats] = field(default_factory=dict)


@dataclass
class Report:
    labels: list[LabelReport]
    genuine_count: int = 0
    impostor_count: int = 0
    genuine_p5: float | None = None
    impostor_max: float | None = None
    impostor_p95: float | None = None
    strong: float | None = None
    in_between: float | None = None
    no_gap: bool = False


def _aware(moment: datetime) -> datetime:
    return moment.astimezone() if moment.tzinfo is None else moment


def parse_label(text: str, names: dict[int, str | None]) -> Label:
    name, sep, span = text.partition("=")
    start_text, sep2, end_text = span.partition("/")
    if not (sep and sep2 and name.strip()):
        raise ValueError(f"label must look like Name=START/END, got {text!r}")
    wanted = name.strip().lower()
    person_id = None
    if wanted == YOU.lower() and 1 in names and not names[1]:
        person_id = 1
    for pid, known in names.items():
        if person_id is None and (known or YOU).lower() == wanted:
            person_id = pid
    if person_id is None:
        known_names = ", ".join(sorted(known or YOU for known in names.values()))
        raise ValueError(f"unknown person {name.strip()!r}; known people: {known_names}")
    start = _aware(datetime.fromisoformat(start_text.strip()))
    end = _aware(datetime.fromisoformat(end_text.strip()))
    if end <= start:
        raise ValueError(f"label {text!r} ends before it starts")
    return Label(name=name.strip(), person_id=person_id, start=start, end=end)


def _pct(values: list[float], q: float) -> float:
    return float(np.percentile(values, q))


def summarise(rows: list[ScoreRow], labels: list[Label]) -> Report:
    all_genuine: list[float] = []
    all_impostor: list[float] = []
    label_reports = []
    for label in labels:
        report = LabelReport(name=label.name)
        genuine: list[float] = []
        impostor: list[float] = []
        by_mic: dict[str, list[float]] = {}
        for row in rows:
            at = _aware(row.at)
            if not (label.start <= at < label.end) or label.person_id not in row.scores:
                continue
            own = row.scores[label.person_id]
            genuine.append(own)
            by_mic.setdefault(row.mic, []).append(own)
            impostor.extend(v for pid, v in row.scores.items() if pid != label.person_id)
        report.turns = len(genuine)
        if genuine:
            report.genuine_min = min(genuine)
            report.genuine_p5 = _pct(genuine, 5)
            report.genuine_median = _pct(genuine, 50)
        if impostor:
            report.impostor_max = max(impostor)
            report.impostor_p95 = _pct(impostor, 95)
        for mic, values in sorted(by_mic.items()):
            report.per_mic[mic] = MicStats(len(values), min(values), _pct(values, 5), _pct(values, 50))
        all_genuine += genuine
        all_impostor += impostor
        label_reports.append(report)

    overall = Report(labels=label_reports, genuine_count=len(all_genuine), impostor_count=len(all_impostor))
    if all_genuine:
        overall.genuine_p5 = _pct(all_genuine, 5)
    if all_impostor:
        overall.impostor_max = max(all_impostor)
        overall.impostor_p95 = _pct(all_impostor, 95)
        overall.strong = math.ceil(round((overall.impostor_max + 0.05) * 100, 6)) / 100
        overall.in_between = round(overall.impostor_p95, 2)
        if overall.genuine_p5 is not None and overall.impostor_max >= overall.genuine_p5:
            overall.no_gap = True
    return overall


def _f(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def format_report(report: Report) -> str:
    lines = ["Percentiles: numpy default (linear interpolation).", ""]
    for lab in report.labels:
        lines.append(f"{lab.name}: {lab.turns} scored turns")
        lines.append(
            f"  own score: min {_f(lab.genuine_min)}, 5th pct {_f(lab.genuine_p5)}, median {_f(lab.genuine_median)}"
        )
        lines.append(
            f"  others' best on these turns: max {_f(lab.impostor_max)}, 95th pct {_f(lab.impostor_p95)}"
        )
        for mic, stats in lab.per_mic.items():
            lines.append(
                f"  mic {mic}: {stats.turns} turns, min {_f(stats.genuine_min)}, "
                f"5th pct {_f(stats.genuine_p5)}, median {_f(stats.genuine_median)}"
            )
        lines.append("")
    lines.append(f"Overall: {report.genuine_count} genuine scores, {report.impostor_count} impostor scores")
    lines.append(f"  genuine 5th pct: {_f(report.genuine_p5)}")
    if report.impostor_max is None:
        lines.append("  no other enrolled person scored on these turns")
        return "\n".join(lines)
    lines.append(f"  impostor max: {_f(report.impostor_max)}, 95th pct: {_f(report.impostor_p95)}")
    lines.append(f"  suggested strong: {report.strong:.2f} (impostor max + 0.05, rounded up)")
    lines.append(f"  suggested in-between floor: {report.in_between:.2f} (impostor 95th pct)")
    if report.no_gap:
        lines.append("  no gap: approach 1 may not be good enough")
    return "\n".join(lines)


def load(database_url: str) -> tuple[list[ScoreRow], dict[int, str | None]]:
    import psycopg

    with psycopg.connect(database_url) as conn:
        names = {pid: name for pid, name in conn.execute("select id, name from people")}
        rows = [
            ScoreRow(at=at, mic=mic or "?", scores={int(k): float(v) for k, v in (scores or {}).items()})
            for at, mic, scores in conn.execute(
                "select at, mic, scores from voice_scores where reason = 'scored' order by at"
            )
        ]
    return rows, names


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--database-url", default="postgresql:///friday")
    parser.add_argument("--label", action="append", required=True, metavar="NAME=START/END")
    args = parser.parse_args(argv)
    rows, names = load(args.database_url)
    try:
        labels = [parse_label(text, names) for text in args.label]
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(format_report(summarise(rows, labels)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
