"""Token use per usage window, back through the ledger's history.

The rows of a graph of token use over time: for each account, one row per
measure (the billing period, the weekly window, each per-model (scoped)
window and the 5-hour window) with one column per window. This module
decides each window's bounds and sums the ledger over it, as a pure
function of the account's stored usage reading, its plan record, the
settings and its token history (``tokens.Ledger.history``); it reads no
file. ``token_windows.py`` does the same for the one window each row of
``cswap list`` shows.

Bounds
------
Billing periods are ``token_windows.billing_periods``: the current period,
as the list's ``since`` takes it, and the ones before it by the same rule.

Weekly limits "reset at a fixed time each week that is assigned to your
account. Your reset day and time stay the same regardless of when you start
using Claude or when your subscription begins" (Anthropic help article
11647753), so every weekly window of a reading ends a whole number of weeks
from its reset, rounded to the second as ``token_windows`` rounds it, and a
reset that has passed still gives the schedule: it rolls forward by whole
weeks, as ``pace.compute_pace`` rolls it. Each per-model window keeps its
own schedule. A row whose reading names no reset takes the newest one
recorded for it (:func:`weekly_anchor`), and has no windows without one.

The running 5-hour window is the one the reading names, while its reset
lies ahead. A past 5-hour window opened at the account's first request
after the one before it reset, so its bounds and sums come from the ledger
(``tokens.py``, "Past 5-hour windows") and are handed in whole. A reading
of an idle 5-hour window names no reset and so no window; the list counts
such a fresh reading's figure from when it was taken.

Sums
----
:class:`TokenIndex` holds one account's requests by send time and its
hourly sums by hour, each with running totals, so a window costs two
bisections per list after one pass over the history. It counts what
``Ledger.span_totals`` counts: the requests sent at or after the start and
before the end, and, for a window that starts before the fold line
(``ingestFrom``), the hourly sums from the hour that holds the start up to
the hour that holds the end.

Complete
--------
A window is complete when its sum is final: it starts at or after the
history start and after every unread file (``tokens.Coverage.covers``), and
a per-model window that starts before the fold line also starts at or
after ``modelsFrom``. A window that ended by the fold line is complete
whatever is still unread, because the ledger drops a request sent before
that line as a copy of one it counted already (``Ledger._record_request``);
the list's figures do not use that rule. A rebuilt 5-hour window draws
with a height only once the recorded readings confirm the rebuild for its
account (:meth:`Series.shown`).
"""

from __future__ import annotations

import bisect
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import accumulate

from claude_swap import oauth, pace, token_windows
from claude_swap.poll_policy import parse_reset_ts
from claude_swap.tokens import FIVE_HOUR_S, HISTORY_S, Coverage

WEEK_S = pace.WEEKLY_PERIOD_S
# The most weeks a row reaches back: those the history keeps, and the one running.
MAX_WEEKS = int(HISTORY_S // WEEK_S) + 1
# Two weekly rows whose running windows end this close run on one schedule:
# resets jitter by under a second around their grid (token_windows).
SAME_SCHEDULE_S = 60.0
_HOUR_S = 3600


@dataclass(frozen=True)
class Window:
    """One column of a row: the tokens sent and received from ``start`` to ``end``.

    ``cache_read`` and ``cache_write`` are part of ``sent``. ``complete``
    says the sum is final (module docstring, "Complete"); ``approximate``
    marks a 5-hour window rebuilt from requests, and ``current`` the window
    still running.
    """

    start: float
    end: float
    sent: int
    received: int
    cache_read: int
    cache_write: int
    complete: bool
    approximate: bool = False
    current: bool = False


@dataclass(frozen=True)
class Series:
    """One row: a measure's windows, oldest first, and the reading behind it.

    ``label`` names the measure (``billing``, ``7d``, a per-model window's
    name, ``5h``). ``pct``, ``resets_at`` (as the usage API sent it) and
    ``fetched_at`` describe the stored reading as read; billing has none.
    ``rebuild_confirmed`` says whether the row's rebuilt windows draw with a
    height.
    """

    label: str
    windows: tuple[Window, ...]
    pct: float | None = None
    resets_at: str | None = None
    fetched_at: float | None = None
    rebuild_confirmed: bool = False

    def shown(self, window: Window) -> bool:
        """Whether ``window`` draws with a height, rather than as not counted in full."""
        return window.complete and (not window.approximate or self.rebuild_confirmed)

    @property
    def now(self) -> Window | None:
        """The running window, if one is."""
        return next((window for window in reversed(self.windows) if window.current), None)

    @property
    def last(self) -> Window | None:
        """The latest closed window that draws with a height."""
        return next(
            (window for window in reversed(self.windows) if not window.current and self.shown(window)),
            None,
        )

    @property
    def peak(self) -> Window | None:
        """The window that sent the most of those drawn with a height, the
        running one included; the latest of equals."""
        best = None
        for window in self.windows:
            if self.shown(window) and (best is None or window.sent >= best.sent):
                best = window
        return best

    def pct_now(self, now: float) -> float | None:
        """The reading's percentage while the window it describes still runs."""
        reset = _reset(self.resets_at)
        return self.pct if reset is not None and reset > now else None


@dataclass(frozen=True)
class AccountSeries:
    """One account's rows. ``anchor`` names what started its billing
    periods (``token_windows.ANCHOR_*``); ``seven_day`` and ``five_hour``
    are None when the reading has no such window, and ``scoped`` holds a
    row per per-model window the reading names, in its order."""

    billing: Series
    anchor: str
    seven_day: Series | None
    scoped: tuple[Series, ...]
    five_hour: Series | None

    def rows(self) -> list[Series]:
        """The rows in the order they are drawn."""
        rows = (self.billing, self.seven_day, *self.scoped, self.five_hour)
        return [row for row in rows if row is not None]


@dataclass(frozen=True)
class GraphAccount:
    """One account of a graph: its slot ``number``, ``email``, ``alias`` and
    organization ``tag`` as the list's header shows them (None when not
    shown), its stored plan record (None when never read) and its rows."""

    number: int
    email: str
    alias: str | None
    tag: str | None
    plan: dict | None
    series: AccountSeries


@dataclass(frozen=True)
class TokenGraph:
    """Every account's rows as of ``now``. ``coverage`` is how far the
    ledger has read, None when nothing was: ``failed`` when an error
    stopped the read, else Claude Code has no transcripts here; there are
    no rows then."""

    accounts: tuple[GraphAccount, ...]
    coverage: Coverage | None
    now: float
    failed: bool = False


class TokenIndex:
    """One account's token history with running totals (module docstring, "Sums").

    ``requests`` are its raw requests in send-time order, each with the
    fields of ``tokens._Request`` (``sent_ts``, ``model``, ``input_tokens``,
    ``cache_read``, ``cache_write``, ``output_tokens``); ``cells`` its
    hourly sums in hour order, each ``(hour start, model, input, cache read,
    cache write, output)``; ``ingest_from`` the ledger's fold line. Both
    lists are what ``tokens.Ledger.history`` returns. The totals of a model
    filter are made when it is first asked for.
    """

    def __init__(self, requests: Sequence, cells: Sequence[tuple], ingest_from: float):
        self._requests = requests
        self._cells = cells
        self._ingest_from = ingest_from
        self._totals: dict[str | None, tuple[tuple[list, ...], tuple[list, ...]]] = {}

    def _running(self, fragment: str | None) -> tuple[tuple[list, ...], tuple[list, ...]]:
        """The running totals of the requests and of the hourly sums of the
        models whose id contains ``fragment``, every model for None."""
        totals = self._totals.get(fragment)
        if totals is None:
            requests, cells = self._requests, self._cells
            if fragment is not None:
                requests = [request for request in requests if fragment in (request.model or "")]
                cells = [cell for cell in cells if fragment in cell[1]]
            totals = self._totals[fragment] = (
                _running_totals(
                    [request.sent_ts for request in requests],
                    [(r.input_tokens, r.cache_read, r.cache_write, r.output_tokens) for r in requests],
                ),
                _running_totals([cell[0] for cell in cells], [cell[2:] for cell in cells]),
            )
        return totals

    def window(self, start: float, end: float, fragment: str | None = None) -> tuple[int, int, int, int]:
        """``(sent, received, cache read, cache write)`` from ``start`` to
        ``end``, of the models whose id contains ``fragment`` when one is given."""
        requests, cells = self._running(fragment)
        sums = _between(requests, start, end)
        if start < self._ingest_from:
            hours = _between(cells, _floor_hour(start), _floor_hour(end))
            sums = tuple(a + b for a, b in zip(sums, hours))
        return sums


def _running_totals(times: list[float], counts: list[tuple[int, int, int, int]]) -> tuple[list, ...]:
    """``times``, then the running totals of sent, received, cache read and
    cache write over ``counts`` (input, cache read, cache write, output),
    each from 0."""
    return (
        times,
        list(accumulate((inp + read + write for inp, read, write, _out in counts), initial=0)),
        list(accumulate((out for _inp, _read, _write, out in counts), initial=0)),
        list(accumulate((read for _inp, read, _write, _out in counts), initial=0)),
        list(accumulate((write for _inp, _read, write, _out in counts), initial=0)),
    )


def _between(totals: tuple[list, ...], start: float, end: float) -> tuple[int, int, int, int]:
    """The four sums of the entries at or after ``start`` and before ``end``."""
    times, *running = totals
    lo = bisect.bisect_left(times, start)
    hi = max(lo, bisect.bisect_left(times, end))
    return tuple(column[hi] - column[lo] for column in running)


def _floor_hour(ts: float) -> float:
    return float(int(ts // _HOUR_S) * _HOUR_S)


def _reset(resets_at: object) -> float | None:
    """A reading's ``resets_at`` to the second, or None when it names none."""
    reset = parse_reset_ts(resets_at) if isinstance(resets_at, str) else None
    return float(round(reset)) if reset is not None else None


def before_history(start: float, coverage: Coverage, per_model: bool = False) -> bool:
    """Whether a window that starts at ``start`` begins before the history
    that holds all of its sum: before the history start, or for a per-model
    window (``per_model``) that starts before the fold line, before
    ``modelsFrom`` (module docstring, "Complete"). True for every window
    while there is no history start."""
    history_from = coverage.history_from
    if history_from is None or start < history_from:
        return True
    return (
        per_model
        and start < coverage.ingest_from
        and (coverage.models_from is None or start < coverage.models_from)
    )


def complete(start: float, end: float, coverage: Coverage, fragment: str | None = None) -> bool:
    """Whether the sum of a window, of the models ``fragment`` selects when
    given, is final (module docstring, "Complete")."""
    if coverage.scanned_at is None or before_history(start, coverage, fragment is not None):
        return False
    return coverage.covers(start) or end <= coverage.ingest_from


def earliest(coverage: Coverage, now: float) -> float:
    """The earliest time a row reaches back to: the history start, else the
    fold line of a first read, else ``now``, which leaves the running
    windows; never past the hourly sums the ledger keeps, nor after ``now``."""
    if coverage.history_from is not None:
        start = coverage.history_from
    elif coverage.ingest_from > 0:
        start = coverage.ingest_from
    else:
        start = now
    return min(now, max(start, now - HISTORY_S))


def weekly_anchor(resets_at: str | None, recorded: Sequence[float] = ()) -> float | None:
    """A reset on a weekly window's schedule, to the second: the reading's
    own, else the newest of the resets ``recorded`` for the same window,
    else None (module docstring, "Bounds")."""
    reset = _reset(resets_at)
    if reset is None and recorded:
        reset = float(round(max(recorded)))
    return reset


def weekly_bounds(anchor: float | None, now: float, since: float) -> list[tuple[float, float]]:
    """The weekly windows of the schedule through ``anchor`` that end after
    ``since``, oldest first; the last one runs at ``now``. Empty without an
    anchor. ``since`` is a time, not minus infinity."""
    if anchor is None:
        return []
    end = anchor + (math.floor((now - anchor) / WEEK_S) + 1) * WEEK_S
    bounds = []
    while end > since:
        bounds.append((end - WEEK_S, end))
        end -= WEEK_S
    bounds.reverse()
    return bounds


def five_hour_bounds(resets_at: str | None, now: float) -> tuple[float, float] | None:
    """The running 5-hour window a reading names, while its reset lies ahead."""
    end = _reset(resets_at)
    if end is None or end <= now:
        return None
    return end - FIVE_HOUR_S, end


def same_schedule(row: Series, other: Series | None) -> bool:
    """Whether two weekly rows run on one schedule, so they can share
    columns: their running windows end within :data:`SAME_SCHEDULE_S`."""
    if other is None or row.now is None or other.now is None:
        return False
    return abs(row.now.end - other.now.end) <= SAME_SCHEDULE_S


def _summed(
    index: TokenIndex,
    bounds: Sequence[tuple[float, float]],
    coverage: Coverage,
    now: float,
    fragment: str | None = None,
) -> tuple[Window, ...]:
    """A window over each of ``bounds`` with its sum, as of ``now``."""
    return tuple(
        Window(
            start, end, *index.window(start, end, fragment),
            complete(start, end, coverage, fragment), current=start <= now < end,
        )
        for start, end in bounds
    )


def _reading(window: dict) -> tuple[float | None, str | None]:
    """A reading window's percentage and reset as read, None where it holds no such value."""
    pct, resets_at = window.get("pct"), window.get("resets_at")
    return (
        pct if isinstance(pct, (int, float)) and not isinstance(pct, bool) else None,
        resets_at if isinstance(resets_at, str) else None,
    )


def account_series(
    index: TokenIndex,
    usage: dict | None,
    fetched_at: float | None,
    anchor_ts: float | None,
    billing_day: int | None,
    coverage: Coverage,
    now: float,
    *,
    since: float | None = None,
    weekly_resets: Mapping[str, Sequence[float]] | None = None,
    five_hour_past: Sequence[tuple] = (),
    rebuild_confirmed: bool = False,
) -> AccountSeries:
    """Return one account's rows.

    ``usage`` is its last good reading (None when it has none: billing
    only), taken at ``fetched_at``; ``anchor_ts`` and ``billing_day``
    decide its billing periods as for the list. Each row starts at the
    window that holds ``since`` (None for the whole history), never before
    :func:`earliest`. ``weekly_resets`` maps a weekly row's label (``7d`` or
    a per-model window's name) to the resets recorded for it, for a reading
    that names none. ``five_hour_past`` are the 5-hour windows the ledger
    placed, oldest first, each ``(start, end, sent, received, cache read,
    cache write, rebuilt)``, and ``rebuild_confirmed`` whether its rebuilt
    ones draw with a height; without them the 5-hour row holds the running
    window the reading names, if any.
    """
    floor = earliest(coverage, now)
    if since is not None:
        floor = max(floor, since)
    periods, anchor = token_windows.billing_periods(anchor_ts, billing_day, now, floor)
    billing = Series("billing", _summed(index, periods, coverage, now))
    if not isinstance(usage, dict):
        return AccountSeries(billing, anchor, None, (), None)
    recorded = weekly_resets or {}

    def weekly(label: str, window: dict, fragment: str | None) -> Series:
        reset = weekly_anchor(window.get("resets_at"), recorded.get(label, ()))
        bounds = weekly_bounds(reset, now, floor)
        return Series(label, _summed(index, bounds, coverage, now, fragment), *_reading(window), fetched_at)

    seven_day = None
    if isinstance(usage.get("seven_day"), dict):
        seven_day = weekly("7d", usage["seven_day"], None)
    scoped = tuple(
        weekly(window["name"], window, token_windows.model_fragment(window["name"]))
        for window in usage.get("scoped") or ()
        if isinstance(window, dict) and isinstance(window.get("name"), str)
    )
    five_hour = None
    window = usage.get("five_hour")
    if isinstance(window, dict):
        windows = [
            Window(
                start, end, sent, received, read, write, complete(start, end, coverage),
                approximate=rebuilt, current=start <= now < end,
            )
            for start, end, sent, received, read, write, rebuilt in five_hour_past
            if end > floor
        ]
        running = five_hour_bounds(window.get("resets_at"), now)
        if running is not None:
            # The reading names the running window exactly; it replaces any
            # window the ledger placed over it.
            windows = [placed for placed in windows if placed.end <= running[0]]
            windows.extend(_summed(index, [running], coverage, now))
        five_hour = Series(
            oauth.FIVE_HOUR_LABEL, tuple(windows), *_reading(window), fetched_at, rebuild_confirmed
        )
    return AccountSeries(billing, anchor, seven_day, scoped, five_hour)
