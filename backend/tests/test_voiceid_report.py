import importlib.util
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

_PATH = Path(__file__).resolve().parents[1] / "scripts" / "voiceid_report.py"
_spec = importlib.util.spec_from_file_location("voiceid_report", _PATH)
vr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(vr)

T0 = datetime(2026, 12, 23, 19, 0, tzinfo=timezone.utc)
NAMES = {1: None, 2: "Carrie"}


def row(minutes, mic, s1, s2):
    return vr.ScoreRow(at=T0 + timedelta(minutes=minutes), mic=mic, scores={1: s1, 2: s2})


def label(name, pid, a, b):
    return vr.Label(name=name, person_id=pid, start=T0 + timedelta(minutes=a), end=T0 + timedelta(minutes=b))


def test_summary_separates_genuine_and_impostor_scores():
    rows = [row(1, "yeti", 0.80, 0.10), row(2, "yeti", 0.70, 0.20), row(3, "laptop", 0.60, 0.30),
            row(11, "yeti", 0.15, 0.75), row(12, "laptop", 0.25, 0.65)]
    report = vr.summarise(rows, [label("Rick", 1, 0, 10), label("Carrie", 2, 10, 20)])
    rick = report.labels[0]
    assert rick.turns == 3
    assert rick.genuine_min == pytest.approx(0.60)
    assert rick.impostor_max == pytest.approx(0.30)
    assert set(rick.per_mic) == {"yeti", "laptop"}
    assert rick.per_mic["yeti"].turns == 2
    assert report.genuine_count == 5
    assert report.impostor_max == pytest.approx(0.30)
    assert report.genuine_p5 > report.impostor_max
    assert report.strong == pytest.approx(0.35)
    assert not report.no_gap
    text = vr.format_report(report)
    assert "no gap" not in text
    assert "strong" in text and "Rick" in text


def test_no_gap_is_reported():
    rows = [row(1, "yeti", 0.50, 0.55), row(2, "yeti", 0.80, 0.20)]
    report = vr.summarise(rows, [label("Rick", 1, 0, 10)])
    assert report.no_gap
    assert "no gap: approach 1 may not be good enough" in vr.format_report(report)


def test_turns_outside_labels_are_ignored():
    rows = [row(1, "yeti", 0.80, 0.10), row(50, "yeti", 0.01, 0.99)]
    report = vr.summarise(rows, [label("Rick", 1, 0, 10)])
    assert report.labels[0].turns == 1
    assert report.impostor_max == pytest.approx(0.10)


def test_single_person_has_no_suggestions():
    rows = [vr.ScoreRow(at=T0, mic="yeti", scores={1: 0.8})]
    report = vr.summarise(rows, [label("Rick", 1, -1, 10)])
    assert report.strong is None
    assert "no other enrolled person scored on these turns" in vr.format_report(report)


def test_parse_label_resolves_name_case_insensitively_and_local_time():
    lab = vr.parse_label("carrie=2026-12-23T19:00/2026-12-23T19:20", NAMES)
    assert lab.person_id == 2
    assert lab.start.tzinfo is not None
    assert lab.end - lab.start == timedelta(minutes=20)


def test_parse_label_person_one_is_you_and_unknown_name_errors():
    assert vr.parse_label("you=2026-12-23T19:00/2026-12-23T19:20", NAMES).person_id == 1
    with pytest.raises(ValueError, match="Carrie"):
        vr.parse_label("Bob=2026-12-23T19:00/2026-12-23T19:20", NAMES)
    with pytest.raises(ValueError):
        vr.parse_label("nonsense", NAMES)


def test_in_between_floor_and_per_mic_lines_are_printed():
    rows = [row(1, "yeti", 0.80, 0.10), row(2, "yeti", 0.70, 0.20), row(3, "laptop", 0.60, 0.30)]
    report = vr.summarise(rows, [label("Rick", 1, 0, 10)])
    assert report.in_between == pytest.approx(0.29)  # p95 of 0.10, 0.20, 0.30 = 0.29
    text = vr.format_report(report)
    assert "suggested in-between floor: 0.29" in text
    assert "mic yeti: 2 turns" in text and "mic laptop: 1 turns" in text


def test_parse_label_you_means_person_one_when_several_are_unnamed():
    names = {1: None, 2: None, 3: "Sam"}
    assert vr.parse_label("you=2026-12-23T19:00/2026-12-23T19:20", names).person_id == 1
    assert vr.parse_label("YOU=2026-12-23T19:00/2026-12-23T19:20", {2: None, 1: None}).person_id == 1
