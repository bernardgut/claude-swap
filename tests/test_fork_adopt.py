"""This machine's token history taken over from the fork build A3 (fork_adopt.py).

A3's ledger (``cache/tokens_ledger.fork.json``, version 4) and readings
(``cache/usage_readings/``) are made up here, with made-up ids, in the
layout A3 writes. The tests go through ``tokens.Ledger`` and
``usage_readings.record``, where the takeover happens.
"""

import dataclasses
import errno
import json
import logging
import os
import pathlib
import stat
import sys
import time
from datetime import datetime, timezone

import pytest

from claude_swap import fork_adopt, token_windows, tokens, usage_readings
from claude_swap.locking import FileLock
from tests.test_tokens import (
    DAY,
    ROSTER,
    _clock,
    _iso,
    _log_lines,
    _owner,
    _reply,
    _stamp,
    _ticking_monotonic,
    _user,
    _with_logins,
    _write,
)

OPUS, FABLE = "claude-opus-5-5", "claude-fable-5-1"
ONE, TWO = ROSTER.tags()["1"], ROSTER.tags()["2"]
H = 3600


@pytest.fixture(autouse=True)
def _utc():
    """Pin the local zone to UTC: log stamps are local times, and UTC repeats
    no hour."""
    if not hasattr(time, "tzset"):
        yield
        return
    with pytest.MonkeyPatch.context() as zone:
        zone.setenv("TZ", "UTC0")
        time.tzset()
        try:
            yield
        finally:
            zone.undo()
            time.tzset()


@pytest.fixture
def env(tmp_path, temp_home):
    """A backup root, the default profile's config home and a project folder."""
    backup = tmp_path / "cswap"
    backup.mkdir()
    config = temp_home / ".claude"
    project = config / "projects" / "-home-x-myproject"
    project.mkdir(parents=True)
    return backup, config, project


def _a3_path(backup):
    return backup / "cache" / "tokens_ledger.fork.json"


def _put_a3(backup, content):
    """Write A3's ledger file, a dict as JSON or the bytes given."""
    path = _a3_path(backup)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content if isinstance(content, bytes) else json.dumps(content).encode("utf-8"))
    return path


def _log_stamp(ts):
    return f"{datetime.fromtimestamp(ts):%Y-%m-%d %H:%M:%S},000"


def _row(sent_ts, session, prompt, model, msg_id, inp, read, write, out):
    """A raw request row in the field order of tokens._Request."""
    return [sent_ts + 2, sent_ts, session, prompt, model, msg_id, inp, read, write, out]


def _a3_ledger(now):
    """A3's ledger: a switch from slot 1 to 2 two days ago, raw rows on both
    sides of it, hourly sums by model, unsplit sums before modelsFrom, two
    stored 5-hour windows, and a read offset."""
    switch = now - 2 * DAY
    window = int(now - 10 * DAY) // 600 * 600
    return {
        "version": 4,
        "scannedAt": now - 60,
        "ingestFrom": tokens._floor_hour(now - 8 * DAY),
        "historyFrom": tokens._floor_hour(now - 40 * DAY),
        "modelsFrom": tokens._floor_hour(now - 30 * DAY),
        "pendingUntil": None,
        "pendingBytes": 0,
        "files": {"0123456789abcdef": {"ino": 1, "off": 99, "n": 1, "last": "s-b:1", "prev": now - 600}},
        "requests": [
            _row(now - 6 * DAY, "s-a", "s-a:1", OPUS, "m1", 100, 1000, 10, 5),
            _row(now - 3 * DAY, "s-a", "s-a:2", FABLE, "m2", 20, 200, 2, 7),
            _row(now - DAY, "s-b", "s-b:1", OPUS, "m3", 30, 300, 3, 9),
            _row(now - 600, "s-b", "s-b:1", FABLE, "m4", 40, 400, 4, 11),
        ],
        "prompts": {
            "s-a:1": [now - 6 * DAY - 5, "s-a", "myproject"],
            "s-a:2": [now - 3 * DAY - 5, "s-a", "myproject"],
            "s-b:1": [now - DAY - 5, "s-b", "other"],
        },
        "events": [[_log_stamp(switch), "switch", "1", "2", None, switch]],
        "hours": {
            ONE: {tokens._hour_key(now - 10 * DAY): {OPUS: [1, 2, 3, 4], FABLE: [5, 6, 7, 8]},
                  tokens._hour_key(now - 20 * DAY): {OPUS: [10, 20, 30, 40]}},
            TWO: {tokens._hour_key(now - 12 * DAY): {FABLE: [100, 200, 300, 400]}},
        },
        "unsplit": {
            ONE: {tokens._hour_key(now - 35 * DAY): [1000, 10]},
            TWO: {tokens._hour_key(now - 33 * DAY): [2000, 20]},
        },
        "windows": {
            ONE: [[window, window + 5 * H, "observed", window + 600, {OPUS: [1, 2, 3, 4]}],
                  [window + 6 * H, window + 11 * H, "rebuilt", None, {FABLE: [5, 6, 7, 8]}]],
        },
    }


def _spans(raw, now):
    """Spans from before the history start to the last five hours, with and
    without a model filter, and closed ones across the fold line."""
    spans = []
    for tag in (ONE, TWO):
        for start in (0.0, raw["historyFrom"], raw["modelsFrom"] - H, raw["modelsFrom"],
                      raw["ingestFrom"] - 3 * H, raw["ingestFrom"], now - 2 * DAY, now - 5 * H):
            spans += [tokens.Span(tag, start, fragment) for fragment in (None, "opus", "fable")]
        spans.append(tokens.Span(tag, raw["historyFrom"], end=raw["ingestFrom"]))
        spans.append(tokens.Span(tag, now - 15 * DAY, "opus", end=now - 2 * DAY))
    return spans


def _a3_events(raw):
    """A3's stored account events as A3 loads and replays them, oldest
    first: an event of another shape is left out, and so is an ``add`` event
    whose stamp and slot an ``addlive`` event also has, as A3's own
    ``_build_timeline`` skips it."""
    stored = raw["events"] if isinstance(raw["events"], list) else []
    events = [tokens._Event(*row) for row in stored if tokens._valid_event(row)]
    live = {(event.stamp, event.a) for event in events if event.kind == "addlive"}
    kept = [event for event in events if not (event.kind == "add" and (event.stamp, event.a) in live)]
    return sorted(kept, key=lambda e: e.ts)


def _a3_unsplit(raw):
    """A3's unsplit hours, ``[sent, received]`` per identity and hour, as A3
    loads them: every entry of another shape left out, and whether one was."""
    stored = raw.get("unsplit")
    unsplit = {}
    lost = stored is not None and not isinstance(stored, dict)
    for tag, cells in (stored if isinstance(stored, dict) else {}).items():
        kept = {key: cell for key, cell in (cells if isinstance(cells, dict) else {}).items()
                if type(key) is str and tokens._HOUR_KEY.fullmatch(key) and tokens._valid_counts(cell, 2)}
        lost = lost or not isinstance(cells, dict) or len(kept) < len(cells)
        if kept:
            unsplit[tag] = kept
    return unsplit, lost


def _a3_counts(raw, spans, roster, saved_at=None):
    """What A3 sums over each span of its ledger, counted here without the
    ledger's code: rows credited by the stored account changes, the hourly
    sums of the models a filter selects and the unsplit sums for a span
    without one, from the hour that holds the start up to the one that holds
    the end, and a filtered span that starts before modelsFrom incomplete.
    An entry the ledger's checks reject is left out, as A3 loads its file,
    and a dropped row or sum moves the history start to A3's last save,
    ``saved_at``."""
    timeline = tokens._build_timeline(_a3_events(raw), roster)
    rows = [tokens._Request(*row) for row in raw["requests"] if tokens._valid_request(row)]
    hours, lost_hours = tokens._model_hours(raw["hours"])
    unsplit, lost_unsplit = _a3_unsplit(raw)
    history_from = raw["historyFrom"]
    if lost_hours or lost_unsplit or len(rows) < len(raw["requests"]):
        history_from = max(history_from, saved_at)
    models_from = max(raw["modelsFrom"], history_from, tokens.Ledger._after_newest_hour(unsplit))
    coverage = tokens.Coverage(raw["scannedAt"], raw["pendingUntil"], raw["pendingBytes"],
                               history_from, raw["ingestFrom"], models_from)
    counts = []
    for span in spans:
        count = tokens.Count()
        for row in rows:
            if (timeline.at(row.sent_ts) == span.tag and row.sent_ts >= span.start
                    and (span.end is None or row.sent_ts < span.end)
                    and (span.fragment is None or span.fragment in row.model)):
                count.sent += row.sent
                count.received += row.output_tokens
        if span.start < raw["ingestFrom"]:
            low = tokens._hour_key(span.start)
            high = tokens._hour_key(span.end) if span.end is not None else None
            for key, models in hours.get(span.tag, {}).items():
                if key >= low and (high is None or key < high):
                    for model, (inp, read, write, out) in models.items():
                        if span.fragment is None or span.fragment in model:
                            count.sent += inp + read + write
                            count.received += out
            if span.fragment is None:
                for key, (sent, received) in unsplit.get(span.tag, {}).items():
                    if key >= low and (high is None or key < high):
                        count.sent += sent
                        count.received += received
            elif span.start < models_from:
                count.complete = False
        count.complete = count.complete and coverage.covers(span.start)
        counts.append(count)
    return counts


def test_a3_s_ledger_taken_over_gives_the_same_sums_totals_coverage_and_windows(env):
    backup, config, _project = env
    now = time.time()
    raw = _a3_ledger(now)
    source = _put_a3(backup, raw)
    spans = _spans(raw, now)
    before = _a3_counts(raw, spans, ROSTER)
    # The whole history of slot 1: unsplit, hourly and raw, sent and received.
    assert (before[0].sent, before[0].received) == (1000 + 6 + 18 + 60 + 1110 + 222, 10 + 4 + 8 + 40 + 5 + 7)
    assert any(not count.complete for count in before) and any(count.complete for count in before)

    ledger = tokens.Ledger(backup, config_dir=config, clock=_clock(now))
    assert ledger.span_totals(spans, ROSTER) == before
    assert ledger.coverage() == tokens.Coverage(
        raw["scannedAt"], None, 0, raw["historyFrom"], raw["ingestFrom"], raw["modelsFrom"])
    assert ledger._windows == {ONE: [tokens._Window(*row) for row in raw["windows"][ONE]]}
    assert ledger.totals(0.0, ROSTER) == {
        "1": {"sent": 1332, "received": 12, "calls": 2, "prompts": 2, "cache_read": 1200,
              "uncertain_calls": 0, "uncertain_sent": 0},
        "2": {"sent": 777, "received": 20, "calls": 2, "prompts": 1, "cache_read": 700,
              "uncertain_calls": 0, "uncertain_sent": 0},
    }
    assert [(p.key, p.account, p.calls, p.sent, p.project) for p in ledger.prompts(0.0, ROSTER)] == [
        ("s-a:1", "1", 1, 1110, "myproject"), ("s-a:2", "1", 1, 222, "myproject"),
        ("s-b:1", "2", 2, 777, "other")]

    # The file built in history/ stands on its own, with A3's last save as its time.
    built = backup / "history" / tokens.CACHE_FILENAME
    saved = json.loads(built.read_bytes())
    assert (saved["version"], saved["files"], saved["sessions"], saved["copies"]) == (
        tokens.CACHE_VERSION, {}, {}, {})
    assert built.stat().st_mtime_ns == source.stat().st_mtime_ns
    reloaded = tokens.Ledger(backup, config_dir=config, clock=_clock(now))
    assert reloaded.span_totals(spans, ROSTER) == before
    assert reloaded.coverage() == ledger.coverage()


def test_a3_s_ledger_saved_mid_read_is_taken_over_with_what_it_had_not_read(env):
    # Until the transcripts are read again, a figure that starts before the
    # newest transcript A3 had not read stays a lower bound, as in A3.
    backup, config, _project = env
    now = time.time()
    raw = _a3_ledger(now) | {"pendingUntil": now - 2 * H, "pendingBytes": 1234}
    _put_a3(backup, raw)
    ledger = tokens.Ledger(backup, config_dir=config, clock=_clock(now))
    assert (ledger.coverage().pending_until, ledger.coverage().pending_bytes) == (now - 2 * H, 1234)
    spans = _spans(raw, now)
    assert ledger.span_totals(spans, ROSTER) == _a3_counts(raw, spans, ROSTER)
    [before, after] = ledger.span_totals([tokens.Span(ONE, now - 3 * H), tokens.Span(ONE, now - H)], ROSTER)
    assert not before.complete and after.complete == (sys.platform != "win32")


def test_a3_s_unsplit_hours_become_cells_of_no_model_and_the_ledger_keeps_no_unsplit_hours(env):
    # Sent as input and received as output: every total over all models
    # stays A3's, while the cache split of those hours is unknown.
    backup, config, _project = env
    now = time.time()
    raw = _a3_ledger(now)
    source = _put_a3(backup, raw)
    before = (source.read_bytes(), source.stat().st_mtime_ns)
    ledger = tokens.Ledger(backup, config_dir=config, clock=_clock(now))
    saved = json.loads(ledger.cache_path.read_bytes())
    assert "unsplit" not in saved and saved["modelsFrom"] == raw["modelsFrom"]
    one, two = tokens._hour_key(now - 35 * DAY), tokens._hour_key(now - 33 * DAY)
    assert saved["hours"][ONE] == {**raw["hours"][ONE], one: {"?": [1000, 0, 0, 10]}}
    assert saved["hours"][TWO] == {**raw["hours"][TWO], two: {"?": [2000, 0, 0, 20]}}
    assert ledger._hours == saved["hours"]
    assert (source.read_bytes(), source.stat().st_mtime_ns) == before


def test_an_unsplit_hour_a3_s_hourly_sums_also_hold_is_added_to_that_hour(env):
    # Its sent and received tokens join the cell of no model the hour holds,
    # and the hour's other models stay.
    backup, config, _project = env
    now = time.time()
    raw = _a3_ledger(now)
    one = tokens._hour_key(now - 35 * DAY)
    raw["hours"][ONE][one] = {OPUS: [1, 2, 3, 4], "?": [5, 6, 7, 8]}
    _put_a3(backup, raw)
    ledger = tokens.Ledger(backup, config_dir=config, clock=_clock(now))
    assert ledger._hours[ONE][one] == {OPUS: [1, 2, 3, 4], "?": [1005, 6, 7, 18]}
    spans = _spans(raw, now)
    assert ledger.span_totals(spans, ROSTER) == _a3_counts(raw, spans, ROSTER)


def test_billing_seven_day_and_previous_figures_of_the_ledger_taken_over_are_a3_s(env):
    # A subscription begun forty-five days ago puts the previous billing
    # period, which ends 14 to 17 days ago whatever the months' lengths,
    # across A3's unsplit hours and the opus hour twenty days ago and before
    # its history start; the weekly and the Fable rows read the raw rows.
    backup, config, _project = env
    now = time.time()
    raw = _a3_ledger(now)
    _put_a3(backup, raw)
    usage = {"seven_day": {"pct": 40.0, "resets_at": _iso(now + 2 * DAY)},
             "scoped": [{"name": "Fable", "pct": 10.0, "resets_at": _iso(now + 6 * DAY)}]}
    rows = {tag: token_windows.account_spans(tag, usage, now - 60, now - 45 * DAY, None, now)[0]
            for tag in (ONE, TWO)}
    assert all(set(spans) == {"period", "previous", "seven_day", "scoped:Fable"} for spans in rows.values())
    previous = rows[ONE]["previous"]
    assert previous.start < raw["historyFrom"] and now - 17 * DAY - H <= previous.end <= now - 14 * DAY
    spans = [span for spans in rows.values() for span in spans.values()]
    ledger = tokens.Ledger(backup, config_dir=config, clock=_clock(now))
    counts = ledger.span_totals(spans, ROSTER)
    assert counts == _a3_counts(raw, spans, ROSTER)
    # Slot 1's previous period: its unsplit hour and the opus hour twenty days ago.
    assert counts[spans.index(previous)] == tokens.Count(1000 + 60, 10 + 40, False)


def test_a_model_figure_that_starts_before_a3_s_model_start_is_a_lower_bound(env):
    # The unsplit hours, taken over as cells of no model, count in no model's
    # figure, and such a figure that starts before modelsFrom is a lower bound.
    backup, config, _project = env
    now = time.time()
    raw = _a3_ledger(now)
    _put_a3(backup, raw)
    ledger = tokens.Ledger(backup, config_dir=config, clock=_clock(now))
    spans = [tokens.Span(ONE, now - 36 * DAY, "opus"), tokens.Span(ONE, raw["modelsFrom"], "opus"),
             tokens.Span(ONE, now - 36 * DAY)]
    counts = ledger.span_totals(spans, ROSTER)
    assert counts == [tokens.Count(60 + 6 + 1110, 40 + 4 + 5, False), tokens.Count(60 + 6 + 1110, 40 + 4 + 5, True),
                      tokens.Count(1000 + 60 + 24 + 1110 + 222, 10 + 40 + 12 + 5 + 7, True)]
    assert counts == _a3_counts(raw, spans, ROSTER)


@pytest.mark.parametrize("models_from", [None, "before-the-unsplit-hours"])
def test_a3_s_model_start_is_carried_no_earlier_than_the_hour_after_its_newest_unsplit_hour(env, models_from):
    # As A3 loads its own file.
    backup, config, _project = env
    now = time.time()
    raw = _a3_ledger(now)
    raw["modelsFrom"] = None if models_from is None else tokens._floor_hour(now - 38 * DAY)
    _put_a3(backup, raw)
    ledger = tokens.Ledger(backup, config_dir=config, clock=_clock(now))
    assert ledger.coverage().models_from == tokens._floor_hour(now - 33 * DAY) + H
    [opus] = ledger.span_totals([tokens.Span(ONE, now - 34 * DAY, "opus")], ROSTER)
    assert not opus.complete


def test_a_ledger_a3_saved_before_its_first_complete_read_keeps_model_figures_before_an_unsplit_hour_lower_bounds(env):
    # A3 saved its ledger with no history start, so this build keeps no
    # modelsFrom, and the first complete read would set both to the history
    # floor, thirty days back, before the unsplit hour eleven days back. As
    # A3 keeps its model start past that hour, a model's figure from twenty
    # days back stays a lower bound.
    backup, config, _project = env
    now = time.time()
    raw = _a3_ledger(now) | {"historyFrom": None, "modelsFrom": None, "hours": {}, "windows": {},
                             "unsplit": {ONE: {tokens._hour_key(now - 11 * DAY): [1000, 10]}}}
    source = _put_a3(backup, raw)
    os.utime(source, (now - 3 * H, now - 3 * H))
    ledger = tokens.Ledger(backup, config_dir=config, clock=_clock(now))
    assert ledger.refresh(ROSTER, force=True) and ledger.coverage().complete
    assert ledger.coverage().history_from == source.stat().st_mtime
    assert ledger.coverage().models_from >= tokens._floor_hour(now - 11 * DAY) + H
    [opus, every] = ledger.span_totals(
        [tokens.Span(ONE, now - 20 * DAY, "opus"), tokens.Span(ONE, now - 20 * DAY)], ROSTER)
    assert not opus.complete and every.sent == 1000 + 1110 + 222


def test_an_a3_ledger_with_no_history_start_and_no_unsplit_hours_gets_its_history_start_from_the_first_complete_read(
    env
):
    # A3 writes an empty unsplit when it has none. Nothing taken or lost
    # moves the history start, so a complete read sets it to the history
    # floor, thirty days back, as A3's own read does.
    backup, config, _project = env
    now = time.time()
    raw = _a3_ledger(now) | {"historyFrom": None, "modelsFrom": None, "hours": {}, "windows": {}, "unsplit": {}}
    source = _put_a3(backup, raw)
    os.utime(source, (now - 3 * H, now - 3 * H))
    ledger = tokens.Ledger(backup, config_dir=config, clock=_clock(now))
    assert ledger.coverage().history_from is None
    assert ledger.refresh(ROSTER, force=True) and ledger.coverage().complete
    assert ledger.coverage().history_from == tokens._floor_hour(now - 30 * DAY)
    [every] = ledger.span_totals([tokens.Span(ONE, now - 20 * DAY)], ROSTER)
    assert every == tokens.Count(1110 + 222, 5 + 7, True)


@pytest.mark.parametrize("unsplit", [[1], 5], ids=["a-list", "a-number"])
def test_an_a3_ledger_with_no_history_start_and_unsplit_hours_of_another_shape_starts_its_history_at_a3_s_last_save(
    env, unsplit
):
    # A loss, as A3 marks one loading its own file: a figure that starts
    # before that save stays a lower bound after a complete read too.
    backup, config, _project = env
    now = time.time()
    raw = _a3_ledger(now) | {"historyFrom": None, "modelsFrom": None, "hours": {}, "windows": {}, "unsplit": unsplit}
    source = _put_a3(backup, raw)
    os.utime(source, (now - 3 * H, now - 3 * H))
    ledger = tokens.Ledger(backup, config_dir=config, clock=_clock(now))
    saved = source.stat().st_mtime
    assert ledger.coverage().history_from == saved
    assert ledger.refresh(ROSTER, force=True) and ledger.coverage().complete
    assert ledger.coverage().history_from == saved
    [every, recent] = ledger.span_totals([tokens.Span(ONE, now - 20 * DAY), tokens.Span(TWO, now - 2 * H)], ROSTER)
    assert (every, recent) == (tokens.Count(1110 + 222, 5 + 7, False), tokens.Count(444, 11, True))


@pytest.mark.parametrize("damage, slot_one", [
    (lambda unsplit, now: unsplit[ONE].update({"not-an-hour": [1, 2]}), 2416),
    (lambda unsplit, now: unsplit[ONE].update({tokens._hour_key(now - 36 * DAY): [1]}), 2416),
    (lambda unsplit, now: unsplit.update({TWO: 5}), 2416),
    (lambda unsplit, now: unsplit.update({ONE: [1000, 10]}), 1416),
], ids=["hour-key", "cell", "tag", "tag-of-slot-one"])
def test_a_damaged_unsplit_hour_is_left_out_and_moves_the_history_start_to_a3_s_last_save(env, damage, slot_one):
    # As A3 marks a loss on its own file: the spans before that save are lower bounds.
    backup, config, _project = env
    now = time.time()
    raw = _a3_ledger(now)
    damage(raw["unsplit"], now)
    source = _put_a3(backup, raw)
    os.utime(source, (now - 3 * H, now - 3 * H))
    ledger = tokens.Ledger(backup, config_dir=config, clock=_clock(now))
    assert ledger.coverage().history_from == source.stat().st_mtime > raw["historyFrom"]
    [count] = ledger.span_totals([tokens.Span(ONE, 0.0)], ROSTER)
    assert (count.sent, count.complete) == (slot_one, False)


@pytest.mark.parametrize("damage", [
    lambda raw: raw.update(modelsFrom=-5),
    lambda raw: raw.update(modelsFrom=float("-inf")),
    lambda raw: raw.update(modelsFrom="x"),
    lambda raw: (raw.update(historyFrom=-5), raw["unsplit"][ONE].update({"not-an-hour": [1, 2]})),
    lambda raw: (raw.update(historyFrom="x"), raw["unsplit"][ONE].update({"not-an-hour": [1, 2]})),
], ids=["model-start-negative", "model-start-minus-infinity", "model-start-text",
        "history-start-negative-and-a-damaged-unsplit-hour", "history-start-text-and-a-damaged-unsplit-hour"])
def test_a_damaged_model_or_history_start_makes_the_load_forget_the_scan_state_as_a3_does(env, damage):
    # As A3 loads its own file: the fold line is the hour after the newest
    # hourly sum, and every figure before A3's last save is a lower bound.
    backup, config, _project = env
    now = time.time()
    raw = _a3_ledger(now)
    damage(raw)
    source = _put_a3(backup, raw)
    os.utime(source, (now - 3 * H, now - 3 * H))
    ledger = tokens.Ledger(backup, config_dir=config, clock=_clock(now))
    saved = source.stat().st_mtime
    assert ledger.coverage() == tokens.Coverage(None, None, 0, saved, tokens._floor_hour(now - 10 * DAY) + H, saved)


@pytest.mark.parametrize("damage, moved", [
    (lambda raw, now: raw.update(unsplit=[1]), True),
    (lambda raw, now: raw.update(unsplit=5), True),
    (lambda raw, now: raw.update(hours=[1]), True),
    (lambda raw, now: raw["hours"].update({ONE: [1]}), True),
    (lambda raw, now: raw["hours"][ONE].update({tokens._hour_key(now - 35 * DAY): [1, 2, 3, 4]}), True),
    (lambda raw, now: raw["hours"][ONE].update({tokens._hour_key(now - 35 * DAY): {"?": [1, 2]}}), True),
    (lambda raw, now: raw["hours"][ONE].update({tokens._hour_key(now - 35 * DAY): {OPUS: [1, 2, 3, 4], "?": [-1]}}),
     True),
    (lambda raw, now: raw.update(events=5), False),
], ids=["unsplit-a-list", "unsplit-a-number", "hours-a-list", "hours-of-slot-one-a-list",
        "models-at-an-unsplit-hour-a-list", "no-model-cell-at-an-unsplit-hour-of-two-counts",
        "no-model-cell-at-an-unsplit-hour-negative-beside-opus", "events-a-number"])
def test_an_a3_ledger_with_entries_of_another_shape_is_taken_over_as_a3_reads_it(env, damage, moved):
    # As A3's load: an entry of another shape is left out, a dropped sum moves
    # the history start to A3's last save, and an unsplit hour still counts.
    # A takeover that failed here would fail at every later load.
    backup, config, _project = env
    now = time.time()
    raw = _a3_ledger(now)
    damage(raw, now)
    source = _put_a3(backup, raw)
    os.utime(source, (now - 3 * H, now - 3 * H))
    ledger = tokens.Ledger(backup, config_dir=config, clock=_clock(now))
    assert ledger.cache_path.exists()
    saved = source.stat().st_mtime
    assert ledger.coverage().history_from == (saved if moved else raw["historyFrom"])
    spans = _spans(raw, now)
    assert ledger.span_totals(spans, ROSTER) == _a3_counts(raw, spans, ROSTER, saved)
    assert ledger.refresh(ROSTER, force=True)


@pytest.mark.parametrize("org", [" (org: personal)", ""], ids=["with-its-organization", "without"])
def test_a_plain_add_a3_s_ledger_holds_as_add_and_as_addlive_is_replayed_once(env, org):
    # A3's ledger holds the add event first, stored by a fork build from
    # before plain adds counted, then the addlive event of the same line,
    # read again. The add only renumbers; the addlive also makes slot 3 the
    # one that pays. Without the organization, as cswap before 0.6.0 logged
    # the line, the identity comes from the slot, which a replayed add has
    # taken away.
    backup, config, project = env
    base = time.time() - 1000
    lines = [(base + 100, "Switched from account 1 to 2"),
             (base + 300, "Added account 3: three@x" + org),
             (base + 500, "Switched from account 3 to 1")]
    _log_lines(backup, *lines)
    events = [list(tokens._parse_event(_stamp(ts) + text)) for ts, text in lines]
    events.insert(1, [events[1][0], "add", *events[1][2:]])
    raw = _a3_ledger(time.time()) | {"requests": [], "prompts": {}, "hours": {}, "unsplit": {}, "windows": {},
                                     "events": events}
    _put_a3(backup, raw)
    _write(project / "s.jsonl", [_user(base + 200), _reply(base + 201, "m1"), _user(base + 400),
                                 _reply(base + 401, "m2"), _user(base + 600), _reply(base + 601, "m3")])
    ledger = tokens.Ledger(backup, config_dir=config)
    ledger.refresh(ROSTER, force=True)
    assert sorted(e.kind for e in ledger._events) == ["addlive", "switch", "switch"]
    assert [p.account for p in ledger.prompts()] == ["2", "3", "1"]


def test_a3_s_rows_around_a_plain_add_held_as_add_and_as_addlive_are_summed_as_a3_sums_them(env):
    # A3's rows sent between a switch to 2, the add of account 3 with no
    # organization and a switch from 3 to 1, taken over and summed with no
    # transcript read: the row after the add is slot 3's, as A3 credits it.
    backup, config, _project = env
    now = time.time()
    base = now - 1000
    lines = [(base + 100, "Switched from account 1 to 2"),
             (base + 300, "Added account 3: three@x"),
             (base + 500, "Switched from account 3 to 1")]
    events = [list(tokens._parse_event(_stamp(ts) + text)) for ts, text in lines]
    events.insert(1, [events[1][0], "add", *events[1][2:]])
    raw = _a3_ledger(now) | {"events": events, "requests": [
        _row(base + 200, "s-a", "s-a:1", OPUS, "m1", 1, 0, 0, 1),
        _row(base + 400, "s-a", "s-a:1", OPUS, "m2", 20, 0, 0, 2),
        _row(base + 600, "s-a", "s-a:1", OPUS, "m3", 300, 0, 0, 3)]}
    _put_a3(backup, raw)
    spans = [tokens.Span(tag, base) for tag in ROSTER.tags().values()]
    ledger = tokens.Ledger(backup, config_dir=config, clock=_clock(now))
    assert [count.sent for count in ledger.span_totals(spans, ROSTER)] == [300, 1, 20]
    assert ledger.span_totals(spans, ROSTER) == _a3_counts(raw, spans, ROSTER)


@pytest.mark.parametrize("live", [None, (0, "4"), (100, "3")],
                         ids=["alone", "beside-an-addlive-of-another-slot", "beside-an-addlive-at-another-time"])
def test_an_add_event_a3_s_ledger_holds_with_no_addlive_of_its_line_stays(env, live):
    # An add from a token only renumbers. A3 keeps its event once the log
    # line has rotated out, as here, where no log is written.
    backup, config, _project = env
    base = time.time() - 1000
    add = tokens._parse_event(_stamp(base + 300) + "Added account 3 from token: three@x")
    events = [list(add)]
    if live is not None:
        later, slot = live
        events.append(list(tokens._parse_event(_stamp(base + 300 + later) + f"Added account {slot}: four@x")))
    raw = _a3_ledger(time.time()) | {"requests": [], "prompts": {}, "hours": {}, "unsplit": {}, "windows": {},
                                     "events": events}
    _put_a3(backup, raw)
    ledger = tokens.Ledger(backup, config_dir=config)
    assert add.kind == "add" and add in ledger._events
    assert len(ledger._events) == len(events)


def test_a_dropped_row_moves_the_history_start_to_a3_s_last_save(env):
    # As A3 marks a loss on its own file: the spans before that save are lower bounds.
    backup, config, _project = env
    now = time.time()
    raw = _a3_ledger(now)
    raw["requests"].append(["not", "a", "row"])
    source = _put_a3(backup, raw)
    os.utime(source, (now - 3 * H, now - 3 * H))
    ledger = tokens.Ledger(backup, config_dir=config, clock=_clock(now))
    assert ledger.coverage().history_from == source.stat().st_mtime > raw["historyFrom"]
    assert len(ledger._requests) == 4


def _transcripts(project, now):
    """A default-login session and its resume, a subagent of it, and a
    ``cswap run`` session on account 2, as Claude Code 2.1.331 writes them."""
    _write(project / "default.jsonl", [
        _owner("acct-1"), _user(now - 3000, "first"), _reply(now - 2999, "m1", inp=10),
        _user(now - 2000, "second"), _reply(now - 1999, "m2", inp=20, out=3),
    ])
    (project / "default" / "subagents").mkdir(parents=True)
    _write(project / "default" / "subagents" / "agent-x.jsonl", [
        _user(now - 1998, "do it"), _reply(now - 1997, "m6", inp=60)])
    _write(project / "resumed.jsonl", [
        _owner("acct-1"), _user(now - 3000, "first"), _reply(now - 2999, "m1", inp=10),
        _user(now - 1000, "third"), _reply(now - 999, "m5", inp=50),
    ])
    _write(project / "run.jsonl", [_owner("acct-2"), _user(now - 1500, "run"), _reply(now - 1499, "m3", inp=7)])


def _as_a3(raw):
    """A ledger file of this build in A3's version 4 layout: no sessions or
    copies, and file entries without the session, start and owner A3 never
    kept."""
    a3 = {key: value for key, value in raw.items() if key not in ("sessions", "copies")}
    a3["version"] = 4
    a3["files"] = {
        key: {name: info[name] for name in ("ino", "off", "n", "last", "prev") if name in info}
        for key, info in raw["files"].items()
    }
    return a3


def test_a_ledger_taken_over_reads_every_transcript_again_within_budget_and_counts_each_request_once(
    env, tmp_path, monkeypatch
):
    backup, config, project = env
    now = time.time()
    _transcripts(project, now)
    roster = _with_logins()
    # What this build reads from the transcripts, and the same ledger as A3 keeps it.
    reference = tokens.Ledger(tmp_path / "reference", config_dir=config)
    reference.refresh(roster, force=True)
    assert reference.totals(0.0, roster)["2"]["sent"] == 7  # the run session, by its owner
    source = _put_a3(backup, _as_a3(json.loads(reference.cache_path.read_bytes())))
    before = (source.read_bytes(), source.stat().st_mtime_ns)
    whole = sum(r.sent for r in reference._requests)

    ledger = tokens.Ledger(backup, config_dir=config)
    # Taken over, credited by time as A3 credits: the run session pays as slot 1.
    assert ledger.totals(0.0, roster).keys() == {"1"}
    assert ledger.totals(0.0, roster)["1"]["sent"] == whole

    monkeypatch.setattr(tokens, "READ_CHUNK", 200)
    monkeypatch.setattr(tokens, "MIN_SCAN_S", 0.0)
    monkeypatch.setattr(tokens, "SAVE_RESERVE_S", 0.0)
    monkeypatch.setattr(tokens, "SAVE_RESERVE_PER_REQUEST_S", 0.0)
    _ticking_monotonic(monkeypatch)
    slices = 0
    for _ in range(100):
        ledger = tokens.Ledger(backup, config_dir=config)  # the next command
        ledger.refresh(roster, deadline=tokens.time.monotonic() + 5, force=True)
        slices += 1
        # Every request counted once at each step of the read.
        assert sum(row["sent"] for row in ledger.totals(0.0, roster).values()) == whole
        if ledger.coverage().complete:
            break
        assert not ledger.coverage().covers(now - 3000)
    assert slices > 1 and ledger.coverage().complete
    # Read again, the ledger holds what this build reads from the transcripts.
    assert ledger.totals(0.0, roster) == reference.totals(0.0, roster)
    assert sorted(ledger._requests) == sorted(reference._requests)
    assert ledger._prompts == reference._prompts
    assert (ledger._sessions, ledger._copies, ledger._files) == (
        reference._sessions, reference._copies, reference._files)
    assert (source.read_bytes(), source.stat().st_mtime_ns) == before


@pytest.mark.parametrize("content", [
    b"not json",
    b'{"version": 4, "requests": [',
    b"[4]",
    json.dumps({"version": 3, "events": [], "hours": {}}).encode(),
    json.dumps({"version": "4", "requests": []}).encode(),
    json.dumps({"requests": []}).encode(),
    b"[" * 100_000 + b"]" * 100_000,
], ids=["not-json", "cut-short", "a-list", "version-3", "version-as-text", "no-version",
        "nested-past-the-recursion-limit"])
def test_an_a3_ledger_that_cannot_be_read_is_set_aside_and_the_ledger_built_from_the_transcripts(
    env, content, caplog
):
    backup, config, project = env
    now = time.time()
    _write(project / "s.jsonl", [_user(now - 10), _reply(now - 9, "m1", inp=42)])
    source = _put_a3(backup, content)
    ledger = tokens.Ledger(backup, config_dir=config, clock=_clock(now))
    [aside] = (backup / "cache").glob("tokens_ledger.fork.json.unusable-*")
    assert aside.read_bytes() == content and not source.exists()
    assert "moved aside" in caplog.text
    assert not (backup / "history" / tokens.CACHE_FILENAME).exists()
    ledger.refresh(ROSTER, force=True)
    assert [r.sent for r in ledger._requests] == [42]
    assert json.loads(ledger.cache_path.read_bytes())["version"] == tokens.CACHE_VERSION


@pytest.mark.parametrize("unreadable", [
    "an-io-error",
    pytest.param("no-read-permission", marks=pytest.mark.skipif(
        sys.platform == "win32" or os.geteuid() == 0, reason="POSIX file modes, which root reads past")),
])
def test_an_a3_ledger_that_cannot_be_opened_stays_and_a_later_load_takes_it_over(env, monkeypatch, caplog, unreadable):
    # An I/O or permission error says nothing of the content: set aside, the
    # ledger would be neither taken over nor found by a reinstalled A3.
    backup, config, project = env
    now = time.time()
    _write(project / "s.jsonl", [_user(now - 10), _reply(now - 9, "m9", inp=42)])
    source = _put_a3(backup, _a3_ledger(now))
    before = source.read_bytes()
    with monkeypatch.context() as patch:
        if unreadable == "an-io-error":
            read_bytes = pathlib.Path.read_bytes

            def failing(path):
                if path == source:
                    raise OSError(errno.EIO, "Input/output error")
                return read_bytes(path)

            patch.setattr(pathlib.Path, "read_bytes", failing)
        else:
            source.chmod(0)
        try:
            ledger = tokens.Ledger(backup, config_dir=config, clock=_clock(now))
            assert not ledger.refresh(ROSTER, force=True)
        finally:
            source.chmod(0o600)
    assert source.read_bytes() == before and not list((backup / "cache").glob("*.unusable-*"))
    assert not ledger.cache_path.exists()
    assert "A3 token ledger not taken over" in caplog.text
    ledger = tokens.Ledger(backup, config_dir=config, clock=_clock(now))
    assert ledger.refresh(ROSTER, force=True)
    assert [count.sent for count in ledger.span_totals([tokens.Span(ONE, 0.0), tokens.Span(TWO, 0.0)], ROSTER)] == [
        2416, 3377 + 42]


def test_an_a3_ledger_of_a_later_version_is_left_alone(env, caplog):
    backup, config, project = env
    now = time.time()
    _write(project / "s.jsonl", [_user(now - 10), _reply(now - 9, "m1", inp=42)])
    later = _a3_ledger(now) | {"version": 5}
    source = _put_a3(backup, later)
    before = source.read_bytes()
    ledger = tokens.Ledger(backup, config_dir=config, clock=_clock(now))
    assert "later version" in caplog.text
    assert source.read_bytes() == before
    assert not list((backup / "cache").glob("*.unusable-*"))
    ledger.refresh(ROSTER, force=True)
    assert [r.sent for r in ledger._requests] == [42]


def test_a_second_load_takes_nothing_over_again(env):
    backup, config, project = env
    now = time.time()
    _write(project / "s.jsonl", [_user(now - 10), _reply(now - 9, "m9", inp=42)])
    raw = _a3_ledger(now)
    source = _put_a3(backup, raw)
    spans = [tokens.Span(ONE, 0.0), tokens.Span(TWO, 0.0)]
    ledger = tokens.Ledger(backup, config_dir=config, clock=_clock(now))
    assert [count.sent for count in ledger.span_totals(spans, ROSTER)] == [2416, 3377]
    ledger.refresh(ROSTER, force=True)
    built = ledger.cache_path
    after_refresh = (built.read_bytes(), built.stat().st_mtime_ns)
    # A3's file changes meanwhile; the ledger in history/ is this build's own now.
    raw["unsplit"][ONE][tokens._hour_key(now - 36 * DAY)] = [9000, 90]
    _put_a3(backup, raw)
    again = tokens.Ledger(backup, config_dir=config, clock=_clock(now))
    assert (built.read_bytes(), built.stat().st_mtime_ns) == after_refresh
    # The request read from the transcript, sent after the switch, is slot 2's.
    assert [count.sent for count in again.span_totals(spans, ROSTER)] == [2416, 3377 + 42]
    assert source.exists() and not list((backup / "cache").glob("*.unusable-*"))


def test_a_load_whose_takeover_fails_saves_nothing_and_a_later_one_takes_a3_s_over(env, monkeypatch, caplog):
    # A ledger built from the transcripts meanwhile would keep A3's from ever being taken over.
    backup, config, project = env
    now = time.time()
    _write(project / "s.jsonl", [_user(now - 10), _reply(now - 9, "m9", inp=42)])
    source = _put_a3(backup, _a3_ledger(now))
    before = source.read_bytes()

    def disk_full(*args, **kwargs):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr("claude_swap.fork_adopt.atomic_write_bytes", disk_full)
    ledger = tokens.Ledger(backup, config_dir=config, clock=_clock(now))
    assert not ledger.refresh(ROSTER, force=True)
    assert not ledger.cache_path.exists() and source.read_bytes() == before
    assert "A3 token ledger not taken over: OSError" in caplog.text
    monkeypatch.undo()
    ledger = tokens.Ledger(backup, config_dir=config, clock=_clock(now))
    assert ledger.refresh(ROSTER, force=True)
    # Slot 1 holds A3's history; the request read from the transcript, sent after the switch, is slot 2's.
    assert [count.sent for count in ledger.span_totals([tokens.Span(ONE, 0.0), tokens.Span(TWO, 0.0)], ROSTER)] == [
        2416, 3377 + 42]


def test_only_the_default_profile_s_ledger_takes_over_a3_s(env, temp_home):
    # A3 read the default profile's transcripts; another config home keeps its own.
    backup, _config, _project = env
    now = time.time()
    source = _put_a3(backup, _a3_ledger(now))
    profile = temp_home / "profile"
    (profile / "projects" / "p").mkdir(parents=True)
    _write(profile / "projects" / "p" / "s.jsonl", [_user(now - 10), _reply(now - 9, "m9", inp=42)])
    ledger = tokens.Ledger(backup, config_dir=profile, clock=_clock(now))
    assert ledger._requests == [] and ledger._hours == {}
    ledger.refresh(ROSTER, force=True)
    assert [r.sent for r in ledger._requests] == [42]
    assert not (backup / "history" / tokens.CACHE_FILENAME).exists()
    assert source.exists()


def test_a_held_ledger_lock_leaves_the_takeover_to_a_later_load(env):
    # The holder is scanning or taking over the ledger itself.
    backup, config, _project = env
    now = time.time()
    _put_a3(backup, _a3_ledger(now))
    (backup / "history").mkdir()
    held = FileLock(backup / "history" / tokens.LOCK_FILENAME, timeout=0)
    assert held.acquire()
    try:
        ledger = tokens.Ledger(backup, config_dir=config, clock=_clock(now))
        assert ledger._requests == [] and not ledger.cache_path.exists()
    finally:
        held.release()
    ledger = tokens.Ledger(backup, config_dir=config, clock=_clock(now))
    assert len(ledger._requests) == 4


def test_a_load_that_found_the_ledger_lock_held_saves_nothing_when_the_holder_built_no_ledger(env, caplog):
    # A holder whose takeover failed or was stopped leaves no ledger file; a
    # ledger this load built from the transcripts would keep A3's from ever
    # being taken over. The log says why this load's figures failed.
    backup, config, project = env
    now = time.time()
    _write(project / "s.jsonl", [_user(now - 10), _reply(now - 9, "m9", inp=42)])
    _put_a3(backup, _a3_ledger(now))
    (backup / "history").mkdir()
    held = FileLock(backup / "history" / tokens.LOCK_FILENAME, timeout=0)
    assert held.acquire()
    try:
        with caplog.at_level(logging.INFO, logger="claude-swap"):
            ledger = tokens.Ledger(backup, config_dir=config, clock=_clock(now))
    finally:
        held.release()
    assert "A3 token ledger not taken over yet: its lock is held" in caplog.text
    assert not ledger.refresh(ROSTER, force=True)
    assert not ledger.cache_path.exists()
    ledger = tokens.Ledger(backup, config_dir=config, clock=_clock(now))
    assert ledger.refresh(ROSTER, force=True)
    # Slot 1 holds A3's history; the request read from the transcript, sent after the switch, is slot 2's.
    assert [count.sent for count in ledger.span_totals([tokens.Span(ONE, 0.0), tokens.Span(TWO, 0.0)], ROSTER)] == [
        2416, 3377 + 42]


def test_a_ledger_another_process_built_while_this_load_took_the_lock_is_kept(env, monkeypatch):
    # Built between this load's first look and its lock, the ledger is that
    # process's own, and taking A3's over would write over it.
    backup, config, project = env
    now = time.time()
    _write(project / "s.jsonl", [_user(now - 10), _reply(now - 9, "m9", inp=42)])
    reference = tokens.Ledger(backup.parent / "reference", config_dir=config, clock=_clock(now))
    assert reference.refresh(ROSTER, force=True)
    built = reference.cache_path.read_bytes()
    source = _put_a3(backup, _a3_ledger(now))
    cache_path = backup / "history" / tokens.CACHE_FILENAME
    acquire = FileLock.acquire

    def built_meanwhile(lock, *args, **kwargs):
        if lock.lock_path.name == tokens.LOCK_FILENAME and not cache_path.exists():
            cache_path.parent.mkdir(exist_ok=True)
            cache_path.write_bytes(built)
        return acquire(lock, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(FileLock, "acquire", built_meanwhile)
        ledger = tokens.Ledger(backup, config_dir=config, clock=_clock(now))
    assert cache_path.read_bytes() == built
    assert [r.sent for r in ledger._requests] == [42]
    assert source.exists() and not list((backup / "cache").glob("*.unusable-*"))


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX file modes")
@pytest.mark.parametrize("readings", [True, False], ids=["with-readings", "ledger-alone"])
def test_the_ledger_and_readings_taken_over_are_readable_by_this_user_only(env, readings):
    backup, config, _project = env
    now = time.time()
    _put_a3(backup, _a3_ledger(now))
    if readings:
        _a3_readings(backup)
    umask = os.umask(0o022)
    try:
        ledger = tokens.Ledger(backup, config_dir=config, clock=_clock(now))
    finally:
        os.umask(umask)
    history = backup / "history"
    assert stat.S_IMODE(history.stat().st_mode) == 0o700
    taken = [ledger.cache_path]
    if readings:
        taken += [history / NOVEMBER, history / DECEMBER, history / usage_readings.STATE_FILENAME]
    assert [stat.S_IMODE(path.stat().st_mode) for path in taken] == [0o600] * len(taken)


def _tree(folder):
    """``folder`` and every entry under it: a file's bytes, and each one's
    modification time."""
    return {
        str(path.relative_to(folder)): (path.read_bytes() if path.is_file() else None, path.stat().st_mtime_ns)
        for path in [folder, *folder.rglob("*")]
    }


def test_the_takeover_and_the_writes_after_it_leave_cache_as_it_was(env):
    # Reinstalled, A3 finds its ledger and readings as it left them.
    backup, config, project = env
    now = time.time()
    _write(project / "s.jsonl", [_user(now - 10), _reply(now - 9, "m9", inp=42)])
    _put_a3(backup, _a3_ledger(now))
    _a3_readings(backup)
    before = _tree(backup / "cache")
    ledger = tokens.Ledger(backup, config_dir=config, clock=_clock(now))
    assert _tree(backup / "cache") == before
    assert ledger.refresh(ROSTER, force=True)
    changed = _reset_reading(T0 + 2 * H, T0 + 60, pct=55.0)
    assert usage_readings.record(backup, [changed], changed.ts) == 1
    assert _tree(backup / "cache") == before


# -- usage readings -------------------------------------------------------------


def _at(text):
    """A UTC time written in ISO 8601, as Unix time."""
    return datetime.fromisoformat(text).timestamp()


T0 = _at("2026-12-14T09:12:03+00:00")
NOVEMBER, DECEMBER = "usage-2026-11.jsonl", "usage-2026-12.jsonl"


def _reset_reading(reset_at, ts, pct=10.0):
    """Slot 1's reading taken at ``ts``, its 5-hour window resetting at ``reset_at``."""
    reset = datetime.fromtimestamp(reset_at, tz=timezone.utc).isoformat()
    return usage_readings.Reading("1", "one@x", "", {"five_hour": {"pct": pct, "resets_at": reset}}, ts)


def _a3_readings(backup, readings=None):
    """A3's readings folder, rows written by the recorder's own code: by
    default one reading in November and one in December, then its state, its
    lock and a file of another kind."""
    scratch = backup.parent / "a3-recorder"
    nov = _at("2026-11-20T08:00:00+00:00")
    for reading in readings or [_reset_reading(nov + 3 * H, nov), _reset_reading(T0 + 2 * H, T0)]:
        assert usage_readings.record(scratch, [reading], reading.ts) == 1
    folder = backup / "cache" / "usage_readings"
    folder.mkdir(parents=True)
    for path in (scratch / "history").glob("usage-*.jsonl"):
        (folder / path.name).write_bytes(path.read_bytes())
    (folder / "state.json").write_bytes((scratch / "history" / usage_readings.STATE_FILENAME).read_bytes())
    (folder / ".lock").write_bytes(b"")
    (folder / "notes.txt").write_bytes(b"not a reading")
    return folder


def _listing(folder):
    return {path.name: path.read_bytes() for path in folder.iterdir()}


def test_a3_s_readings_are_copied_into_history_once_and_left_as_they_were(env):
    backup, config, _project = env
    folder = _a3_readings(backup)
    before = _listing(folder)
    tokens.Ledger(backup, config_dir=config)
    history = backup / "history"
    assert (history / NOVEMBER).read_bytes() == before[NOVEMBER]
    assert (history / DECEMBER).read_bytes() == before[DECEMBER]
    assert (history / usage_readings.STATE_FILENAME).read_bytes() == before["state.json"]
    assert not (history / ".lock").exists() and not (history / "notes.txt").exists()
    assert _listing(folder) == before
    assert usage_readings.first_row_at(backup) == _at("2026-11-20T08:00:00+00:00")
    # A3's folder changes meanwhile; the readings in history/ are this build's own now.
    (folder / DECEMBER).write_bytes(before[DECEMBER] + b'{"ts":"2026-12-14T10:00:00Z"}\n')
    tokens.Ledger(backup, config_dir=config)
    assert (history / DECEMBER).read_bytes() == before[DECEMBER]


def test_a_recorder_pass_copies_a3_s_readings_before_it_writes(env):
    backup, _config, _project = env
    last = _reset_reading(T0 + 3 * H, T0 - 60)
    folder = _a3_readings(backup, [last])
    a3_rows = (folder / DECEMBER).read_bytes()
    # The same reading a minute on is no change from A3's last row: its state came across.
    assert usage_readings.record(backup, [dataclasses.replace(last, ts=T0)], T0) == 0
    assert (backup / "history" / DECEMBER).read_bytes() == a3_rows
    changed = _reset_reading(T0 + 3 * H, T0 + 1, pct=55.0)
    assert usage_readings.record(backup, [changed], T0 + 1) == 1
    rows = (backup / "history" / DECEMBER).read_bytes().splitlines()
    assert rows[:-1] == a3_rows.splitlines() and json.loads(rows[-1])["h5"] == 55
    assert (folder / DECEMBER).read_bytes() == a3_rows


def test_the_readings_state_is_copied_once_and_the_recorder_s_own_is_never_replaced(env):
    backup, config, _project = env
    _a3_readings(backup)
    tokens.Ledger(backup, config_dir=config)
    state = backup / "history" / usage_readings.STATE_FILENAME
    changed = _reset_reading(T0 + 2 * H, T0 + 60, pct=55.0)
    assert usage_readings.record(backup, [changed], changed.ts) == 1
    recorded = state.read_bytes()
    tokens.Ledger(backup, config_dir=config)
    assert state.read_bytes() == recorded
    # The same reading a minute on is no change from the recorder's own last row.
    again = dataclasses.replace(changed, ts=T0 + 120)
    assert usage_readings.record(backup, [again], again.ts) == 0
    assert state.read_bytes() == recorded


def test_a_held_readings_lock_leaves_the_copy_to_its_holder_or_a_later_load(env):
    # The holder is a recorder pass, which copies them itself before it writes.
    backup, config, _project = env
    folder = _a3_readings(backup)
    history = backup / "history"
    history.mkdir()
    held = FileLock(history / usage_readings.LOCK_FILENAME, timeout=0)
    assert held.acquire()
    try:
        tokens.Ledger(backup, config_dir=config)
        assert not list(history.glob("usage-*"))
    finally:
        held.release()
    tokens.Ledger(backup, config_dir=config)
    assert (history / NOVEMBER).read_bytes() == (folder / NOVEMBER).read_bytes()
    assert (history / usage_readings.STATE_FILENAME).read_bytes() == (folder / "state.json").read_bytes()


def test_a3_s_readings_are_copied_also_by_a_load_whose_ledger_takeover_failed(env, monkeypatch):
    backup, config, _project = env
    now = time.time()
    _put_a3(backup, _a3_ledger(now))
    folder = _a3_readings(backup)
    history = backup / "history"
    write = fork_adopt.atomic_write_bytes

    def disk_full(path, data, *args, **kwargs):
        if pathlib.Path(path).name == tokens.CACHE_FILENAME:
            raise OSError(errno.ENOSPC, "No space left on device")
        return write(path, data, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(fork_adopt, "atomic_write_bytes", disk_full)
        ledger = tokens.Ledger(backup, config_dir=config, clock=_clock(now))
    assert not ledger.cache_path.exists() and not ledger.refresh(ROSTER, force=True)
    for name in (NOVEMBER, DECEMBER):
        assert (history / name).read_bytes() == (folder / name).read_bytes()
    assert (history / usage_readings.STATE_FILENAME).read_bytes() == (folder / "state.json").read_bytes()


def test_a_pass_that_stopped_partway_is_completed_and_keeps_its_copies(env):
    backup, config, _project = env
    folder = _a3_readings(backup)
    history = backup / "history"
    history.mkdir()
    (history / NOVEMBER).write_bytes(b"a copy a stopped pass made\n")
    tokens.Ledger(backup, config_dir=config)
    assert (history / NOVEMBER).read_bytes() == b"a copy a stopped pass made\n"
    assert (history / DECEMBER).read_bytes() == (folder / DECEMBER).read_bytes()
    assert (history / usage_readings.STATE_FILENAME).read_bytes() == (folder / "state.json").read_bytes()


@pytest.mark.parametrize("first", ["a-ledger-load", "a-recorder-pass"])
def test_a_readings_copy_that_cannot_be_written_stops_before_the_state_and_a_later_pass_completes_it(
    env, monkeypatch, first
):
    # The state marks the copy done, and so does the recorder's own: either
    # written after a month that failed would leave that month out for good.
    backup, config, _project = env
    folder = _a3_readings(backup)
    history = backup / "history"
    write = fork_adopt.atomic_write_bytes

    def disk_full(path, data, *args, **kwargs):
        if pathlib.Path(path).name == NOVEMBER:
            raise OSError(errno.ENOSPC, "No space left on device")
        return write(path, data, *args, **kwargs)

    changed = _reset_reading(T0 + 2 * H, T0 + 60, pct=55.0)
    with monkeypatch.context() as patch:
        patch.setattr(fork_adopt, "atomic_write_bytes", disk_full)
        if first == "a-ledger-load":
            tokens.Ledger(backup, config_dir=config)
        else:
            assert usage_readings.record(backup, [changed], changed.ts) == 0
    assert not list(history.glob("usage-*"))
    assert usage_readings.record(backup, [changed], changed.ts) == 1
    assert (history / NOVEMBER).read_bytes() == (folder / NOVEMBER).read_bytes()
    rows = (history / DECEMBER).read_bytes().splitlines()
    assert rows[:-1] == (folder / DECEMBER).read_bytes().splitlines() and json.loads(rows[-1])["h5"] == 55


def test_a_recorder_pass_whose_copy_of_a3_s_readings_state_cannot_be_written_writes_nothing_and_a_later_one_copies_it(
    env, monkeypatch
):
    # A row of its own would come with a state of its own, which marks the
    # copy done, so A3's state would never be copied.
    backup, _config, _project = env
    folder = _a3_readings(backup)
    history = backup / "history"
    write = fork_adopt.atomic_write_bytes

    def disk_full(path, data, *args, **kwargs):
        if pathlib.Path(path).name == usage_readings.STATE_FILENAME:
            raise OSError(errno.ENOSPC, "No space left on device")
        return write(path, data, *args, **kwargs)

    # A3's last reading a minute on: no change once A3's state is copied.
    same = _reset_reading(T0 + 2 * H, T0 + 60)
    with monkeypatch.context() as patch:
        patch.setattr(fork_adopt, "atomic_write_bytes", disk_full)
        assert usage_readings.record(backup, [same], same.ts) == 0
    assert not (history / usage_readings.STATE_FILENAME).exists()
    assert (history / DECEMBER).read_bytes() == (folder / DECEMBER).read_bytes()
    assert usage_readings.record(backup, [same], same.ts) == 0
    assert (history / usage_readings.STATE_FILENAME).read_bytes() == (folder / "state.json").read_bytes()


def test_a_readings_file_that_cannot_be_read_is_left_out_and_the_copy_goes_on(env, monkeypatch):
    # It may never be readable, and the recorder writes nothing until the copy is done.
    backup, config, _project = env
    folder = _a3_readings(backup)
    history = backup / "history"
    read_bytes = pathlib.Path.read_bytes

    def failing(path):
        if path == folder / NOVEMBER:
            raise OSError(errno.EIO, "Input/output error")
        return read_bytes(path)

    with monkeypatch.context() as patch:
        patch.setattr(pathlib.Path, "read_bytes", failing)
        tokens.Ledger(backup, config_dir=config)
    assert not (history / NOVEMBER).exists()
    assert (history / DECEMBER).read_bytes() == (folder / DECEMBER).read_bytes()
    assert (history / usage_readings.STATE_FILENAME).read_bytes() == (folder / "state.json").read_bytes()


def test_a_readings_copy_stopped_partway_is_completed_by_the_next_pass_with_the_state_last(env, monkeypatch):
    # Stopped by Ctrl-C, or killed, after a month file, the pass leaves the
    # state still to copy, so the next one copies on.
    backup, config, _project = env
    folder = _a3_readings(backup)
    history = backup / "history"
    write = fork_adopt.atomic_write_bytes

    def stopped(path, data, *args, **kwargs):
        if pathlib.Path(path).name == DECEMBER:
            raise KeyboardInterrupt
        return write(path, data, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(fork_adopt, "atomic_write_bytes", stopped)
        with pytest.raises(KeyboardInterrupt):
            tokens.Ledger(backup, config_dir=config)
    assert [path.name for path in history.glob("usage-*")] == [NOVEMBER]
    tokens.Ledger(backup, config_dir=config)
    assert (history / DECEMBER).read_bytes() == (folder / DECEMBER).read_bytes()
    assert (history / usage_readings.STATE_FILENAME).read_bytes() == (folder / "state.json").read_bytes()


def test_the_fold_places_windows_by_the_resets_a3_recorded(env):
    backup, config, project = env
    now = time.time()
    at = tokens._floor_hour(now - 10 * DAY) + 1234
    _write(project / "s.jsonl", [_user(at), _reply(at + 1, "m1")])
    _a3_readings(backup, [_reset_reading(at - 1000 + 5 * H, at)])
    ledger = tokens.ledger_for(backup, config)
    ledger.clock = _clock(now)
    ledger.refresh(ROSTER, force=True)
    [window] = ledger._windows[ONE]
    assert (window.start, window.source) == (int(at) - 1000, "observed")
