"""The spans behind the token figures of cswap list (token_windows.py)."""

from __future__ import annotations

import time
from datetime import datetime, timedelta, timezone

import pytest

from claude_swap import token_windows
from claude_swap.tokens import Count, Span

DAY = 86400.0
WEEK = 7 * DAY


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")


class TestWindowStart:
    def test_an_open_window_starts_a_length_before_its_reset(self):
        now = 1_800_000_000.0
        window = {"pct": 40.0, "resets_at": _iso(now + 3600 + 0.371)}
        assert token_windows.window_start(window, token_windows.FIVE_HOUR_S, now - 60, now) == pytest.approx(now + 3600 - 5 * 3600)

    def test_jitter_is_rounded_away(self):
        now = 1_800_000_000.0
        start = token_windows.window_start({"pct": 1.0, "resets_at": _iso(now + 3599.6)}, 3600, now, now)
        assert start == now  # 3599.6 rounds to 3600

    def test_a_passed_reset_gives_no_figure(self):
        now = 1_800_000_000.0
        assert token_windows.window_start({"pct": 40.0, "resets_at": _iso(now - 1)}, 3600, now - 7200, now) is None

    def test_no_window_open_counts_since_a_fresh_reading(self):
        now = 1_800_000_000.0
        assert token_windows.window_start({"pct": 0.0}, token_windows.FIVE_HOUR_S, now - 600, now) == now - 600

    def test_no_window_open_but_a_stale_reading_gives_no_figure(self):
        now = 1_800_000_000.0
        assert token_windows.window_start({"pct": 0.0}, token_windows.FIVE_HOUR_S, now - 6 * 3600, now) is None

    @pytest.mark.parametrize("window", [None, {"pct": None}, {"pct": 12.0}, {"pct": 0.0, "resets_at": "garbage"}])
    def test_nothing_to_go_on_gives_no_figure(self, window):
        now = 1_800_000_000.0
        if window and window.get("resets_at") == "garbage":
            # Unreadable reset, pct 0 and a fresh reading: counts since the reading.
            assert token_windows.window_start(window, 3600, now - 10, now) == now - 10
            return
        assert token_windows.window_start(window, 3600, now - 10, now) is None


@pytest.mark.parametrize("name, fragment", [
    ("Fable", "fable"), ("Opus 4.8", "opus-4-8"), ("  Sonnet 4.5 ", "sonnet-4-5"),
])
def test_model_fragment(name, fragment):
    assert token_windows.model_fragment(name) == fragment


def test_the_fragment_selects_the_model_family_only():
    assert token_windows.model_fragment("Fable") in "claude-fable-5-1"
    assert token_windows.model_fragment("Opus 4.8") not in "claude-opus-5-5"


class TestPeriodStart:
    def _utc(self, *args) -> float:
        return datetime(*args, tzinfo=timezone.utc).timestamp()

    def test_anniversary_this_month_when_it_has_passed(self):
        anchor = self._utc(2026, 3, 14, 7, 30)
        now = self._utc(2026, 12, 20, 12, 0)
        start, label = token_windows.period_start(anchor, None, now)
        assert (start, label) == (self._utc(2026, 12, 14, 7, 0), "subscription")

    def test_previous_month_when_the_anniversary_is_still_ahead(self):
        anchor = self._utc(2026, 3, 14, 7, 30)
        now = self._utc(2026, 12, 3, 12, 0)
        start, _label = token_windows.period_start(anchor, None, now)
        assert start == self._utc(2026, 11, 14, 7, 0)

    def test_january_falls_back_to_december(self):
        anchor = self._utc(2026, 3, 20, 0, 0)
        now = self._utc(2027, 1, 5, 0, 0)
        start, _label = token_windows.period_start(anchor, None, now)
        assert start == self._utc(2026, 12, 20, 0, 0)

    @pytest.mark.parametrize("year, month, last", [(2026, 2, 28), (2028, 2, 29), (2026, 4, 30)])
    def test_a_31st_anchor_clamps_to_the_month_end(self, year, month, last):
        anchor = self._utc(2025, 10, 31, 9, 0)
        now = self._utc(year, month, last, 23, 0)
        start, _label = token_windows.period_start(anchor, None, now)
        assert start == self._utc(year, month, last, 9, 0)

    def test_the_setting_starts_at_local_midnight(self):
        now = time.time()
        local_now = datetime.fromtimestamp(now).astimezone()
        day = min(local_now.day, 28)
        start, label = token_windows.period_start(None, day, now)
        started = datetime.fromtimestamp(start).astimezone()
        assert label == "setting"
        assert (started.day, started.hour, started.minute) == (day, 0, 0)
        assert start <= now

    def test_a_setting_day_still_ahead_uses_last_month(self):
        now = time.time()
        local_now = datetime.fromtimestamp(now).astimezone()
        if local_now.day == 31:
            return
        start, _label = token_windows.period_start(None, local_now.day + 1 if local_now.day < 28 else 28, now)
        assert 27 * DAY < now - start < 32 * DAY or now - start < DAY

    def test_the_calendar_month_is_the_last_resort(self):
        now = time.time()
        start, label = token_windows.period_start(None, None, now)
        started = datetime.fromtimestamp(start).astimezone()
        assert label == "calendar"
        assert (started.day, started.hour) == (1, 0)
        assert 0 <= now - start < 32 * DAY

    def test_the_subscription_anchor_wins_over_the_setting(self):
        anchor = self._utc(2026, 3, 14, 0, 0)
        _start, label = token_windows.period_start(anchor, 20, self._utc(2026, 12, 20))
        assert label == "subscription"


class TestAccountSpans:
    def test_rows_with_a_window_get_a_span_and_scoped_rows_a_fragment(self):
        now = 1_800_000_000.0
        usage = {
            "five_hour": {"pct": 0.0},
            "seven_day": {"pct": 50.0, "resets_at": _iso(now + 2 * DAY)},
            "scoped": [{"name": "Fable", "pct": 100.0, "resets_at": _iso(now + 2 * DAY)}],
        }
        spans, anchor = token_windows.account_spans("tag", usage, now - 100, None, None, now)
        assert anchor == "calendar"
        assert spans["five_hour"] == Span("tag", now - 100)
        assert spans["seven_day"] == Span("tag", now + 2 * DAY - WEEK)
        assert spans["scoped:Fable"] == Span("tag", now + 2 * DAY - WEEK, "fable")
        assert spans["period"].tag == "tag"

    def test_no_reading_gives_the_period_only(self):
        spans, _anchor = token_windows.account_spans("tag", None, None, None, None, 1_800_000_000.0)
        assert list(spans) == ["period"]

    def test_a_passed_window_has_no_span(self):
        now = 1_800_000_000.0
        usage = {"seven_day": {"pct": 50.0, "resets_at": _iso(now - 5)}}
        spans, _anchor = token_windows.account_spans("tag", usage, now - 100, None, None, now)
        assert "seven_day" not in spans


def test_assemble_maps_counts_back_to_figures():
    spans = {
        "period": Span("t", 1.0), "five_hour": Span("t", 2.0),
        "scoped:Fable": Span("t", 3.0, "fable"), "scoped:Opus": Span("t", 4.0, "opus"),
    }
    counts = {
        "period": Count(10, 1, True), "five_hour": Count(5, 2, False),
        "scoped:Fable": Count(3, 3, True),
    }
    acct = token_windows.assemble(spans, counts, "setting")
    assert acct.period == token_windows.Figure(1.0, 10, 1, True)
    assert acct.five_hour == token_windows.Figure(2.0, 5, 2, False)
    assert acct.seven_day is None
    assert list(acct.scoped) == ["Fable"]  # no count, no figure
    assert acct.figure("5h") == acct.five_hour
    assert acct.figure("Fable") == acct.scoped["Fable"]
    assert acct.figure("7d") is None
