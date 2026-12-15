"""Token figures checked against this computer's real Claude Code transcripts.

Opt-in and never part of CI: run with

    CSWAP_LIVE_TOKENS=1 CSWAP_LIVE_CLAUDE_DIR=~/.claude \\
    CSWAP_LIVE_DATA_DIR=~/.local/share/claude-swap uv run pytest tests/test_tokens_live.py -n 0 -v -s

``CSWAP_LIVE_CLAUDE_DIR`` names the Claude Code config home cswap reads:
``$CLAUDE_CONFIG_DIR`` when that is set, else ``~/.claude``. L9 runs only
with ``CSWAP_LIVE_SNAPSHOT`` set to a copy of the fork build A3's
``cache/tokens_ledger.fork.json``.

The real paths come from the environment only; nothing here falls back to
the home directory, so the suite's temporary-home isolation stays intact.
They are read and never written: every ledger built here lives under the
test's temporary directory, and the conftest guard refuses writes anywhere
near the real store. Output names slots, plans, per-model windows, counts,
sums and dates; never an email, a path or any transcript content. The
roster comes from ``cache/usage.json`` (the rows carry an email and
organization id) and holds no stored login, so L1 to L10 credit every
request by the account changes in the log, as A3 does. L11 adds the stored
logins of ``sequence.json`` (account and organization ids) and reports what
crediting a ``cswap run`` session by its ``session-owner`` record changes.

L12 to L14 build what ``cswap tokens --graph`` and its ``--quota`` draw by
the functions the graph calls, from the stored readings of
``cache/usage.json``, the plan records and the usage readings recorded in
the data folder's ``history/``, and credit as the graph does: with the
stored logins of ``sequence.json``. Each sets what it builds against a
recount by the documented rules. They run on a read of their own of the
transcripts (``one-shot``), credited so, on a copy of the ledger cswap
keeps for these transcripts in ``history/`` (``kept``), loaded in a
temporary backup root and never refreshed, and on that copy with a
transcript marked unread and no 5-hour window placed by a reading
(``unread``): L12 on all three, L13 on the copies, L14 on the read and the
copy.
"""

from __future__ import annotations

import bisect
import copy
import functools
import hashlib
import json
import math
import os
import re
import shutil
import statistics
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import pytest

from claude_swap import (
    fork_adopt,
    settings,
    subscription,
    token_quota,
    token_series,
    token_windows,
    tokens,
    usage_readings,
)
from claude_swap.poll_policy import parse_reset_ts

LIVE = os.environ.get("CSWAP_LIVE_TOKENS") == "1"
CLAUDE_DIR = os.environ.get("CSWAP_LIVE_CLAUDE_DIR", "")
DATA_DIR = os.environ.get("CSWAP_LIVE_DATA_DIR", "")
# Optional log stamp (YYYY-MM-DD HH:MM:SS,mmm) where L8 splits its count.
SWITCHES_UNTIL = os.environ.get("CSWAP_LIVE_SWITCHES_UNTIL", "")
# Optional copy of A3's tokens_ledger.fork.json for L9.
SNAPSHOT = os.environ.get("CSWAP_LIVE_SNAPSHOT", "")

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(
        not (LIVE and CLAUDE_DIR and DATA_DIR),
        reason="opt-in: CSWAP_LIVE_TOKENS=1 CSWAP_LIVE_CLAUDE_DIR CSWAP_LIVE_DATA_DIR",
    ),
]

# Requests younger than this are left out of equality checks: Claude Code
# may still be writing them while two ledgers read.
SETTLE_S = 120.0
ROSTER_MAX_AGE_S = 86400.0


def _claude_dir() -> Path:
    return Path(os.path.expanduser(CLAUDE_DIR))


def _data_dir() -> Path:
    return Path(os.path.expanduser(DATA_DIR))


@pytest.fixture(scope="module", autouse=True)
def _default_profile():
    """Make ``CSWAP_LIVE_CLAUDE_DIR`` the default profile's config home for
    the whole module. A ledger's file is named by it
    (``tokens._ledger_names``): the module's ledger and L3's warm loads then
    share one file whatever ``$HOME`` each test runs under, and L9's first
    load takes A3's over, as only the default profile's ledger does."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(tokens, "get_default_claude_config_home", _claude_dir)
        yield


@pytest.fixture(scope="module")
def t0() -> float:
    return time.time()


@pytest.fixture(scope="module")
def usage_rows() -> dict[str, dict]:
    """Slot -> usage.json row, for slots read within a day (stale rows name
    slots that were renumbered or removed), the freshest slot per identity."""
    raw = json.loads((_data_dir() / "cache" / "usage.json").read_text(encoding="utf-8"))
    now = time.time()
    by_identity: dict[str, tuple[float, str, dict]] = {}
    for slot, row in (raw.get("accounts") or {}).items():
        if not isinstance(row, dict) or not row.get("email"):
            continue
        read_at = row.get("lastAttemptAt") or row.get("fetchedAt") or 0
        if now - read_at > ROSTER_MAX_AGE_S:
            continue
        key = subscription.identity_key(row["email"], row.get("organizationUuid") or "")
        if key not in by_identity or read_at > by_identity[key][0]:
            by_identity[key] = (read_at, slot, row)
    return {slot: row for _at, slot, row in by_identity.values()}


@pytest.fixture(scope="module")
def roster(usage_rows) -> tokens.Roster:
    slots = {
        slot: subscription.identity_key(row["email"], row.get("organizationUuid") or "")
        for slot, row in usage_rows.items()
    }
    assert slots, "no usage rows read within a day"
    return tokens.Roster(slots, None)


@pytest.fixture(scope="module")
def ledger(tmp_path_factory, roster, t0) -> tokens.Ledger:
    """One unbounded read of every transcript, with the clock frozen at ``t0``."""
    backup = tmp_path_factory.mktemp("one-shot")
    led = tokens.Ledger(
        backup, config_dir=_claude_dir(), log_path=_data_dir() / "claude-swap.log", clock=lambda: t0
    )
    started = time.monotonic()
    led.refresh(roster, force=True)
    print(f"\none-shot read: {time.monotonic() - started:.1f}s, {len(led._requests)} raw requests, "
          f"{sum(len(h) for h in led._hours.values())} hourly cells, {len(led._events)} events")
    assert led.coverage().complete
    return led


def _settled(led: tokens.Ledger, t0: float) -> dict[str, tuple[float, int, int, str | None]]:
    """msg id -> (sent_ts, sent, output, model) for requests old enough to be settled."""
    return {
        r.msg_id: (r.sent_ts, r.sent, r.output_tokens, r.model)
        for r in led._requests
        if r.msg_id and r.ts <= t0 - SETTLE_S
    }


# -- L1: an independent recount ---------------------------------------------


def _oracle_requests(led: tokens.Ledger, t0: float, since: float | None = None) -> dict[str, list]:
    """A second reading of the same bytes, with none of the ledger's code:
    msg id -> [sent_ts, sent, output, model], by the documented rules (send
    time from the previous record, retries, dedupe by earliest send time and
    largest output). Each file is read up to the offset the ledger recorded.
    As in the ledger's one read, copies sent before the history start are
    never seen, the rest are merged, and only then does a request sent
    before ``since`` (the fold line unless given) leave the raw rows."""
    found: dict[str, list] = {}
    for path in led.projects_dir.rglob("*.jsonl"):
        info = led._files.get(tokens._file_key(path))
        if info is None or not info.get("off"):
            continue
        with open(path, "rb") as fh:
            data = fh.read(info["off"])
        prev = None
        for raw in data.split(b"\n"):
            if not raw:
                continue
            try:
                rec = json.loads(raw)
            except ValueError:
                continue
            if not isinstance(rec, dict):
                continue
            try:
                from datetime import datetime
                ts = datetime.fromisoformat(str(rec.get("timestamp")).replace("Z", "+00:00")).timestamp()
            except (ValueError, TypeError):
                continue
            kind = rec.get("type")
            if kind == "system" and rec.get("subtype") == "api_error" and isinstance(rec.get("retryInMs"), (int, float)):
                prev = ts + rec["retryInMs"] / 1000
                continue
            if kind not in ("user", "assistant"):
                continue
            if kind == "assistant":
                msg = rec.get("message") or {}
                usage, model, msg_id = msg.get("usage"), msg.get("model"), msg.get("id")
                if isinstance(usage, dict) and model not in (None, "<synthetic>") and msg_id:
                    sent_ts = prev if prev is not None and 0 <= ts - prev <= 15 * 60 else ts
                    sent = int(usage.get("input_tokens") or 0) + int(usage.get("cache_read_input_tokens") or 0) + int(usage.get("cache_creation_input_tokens") or 0)
                    out = int(usage.get("output_tokens") or 0)
                    if sent_ts >= led._history_from:
                        seen = found.get(msg_id)
                        if seen is None:
                            found[msg_id] = [sent_ts, sent, out, model, ts]
                        else:
                            if sent_ts < seen[0]:
                                seen[0], seen[3] = sent_ts, model
                            seen[2] = max(seen[2], out)
                            seen[4] = min(seen[4], ts)
            prev = ts
    since = led._ingest_from if since is None else since
    return {k: v for k, v in found.items() if v[0] >= since and v[4] <= t0 - SETTLE_S}


def test_l1_the_ledger_matches_an_independent_recount(ledger, t0, roster):
    oracle = _oracle_requests(ledger, t0)
    mine = _settled(ledger, t0)
    assert set(oracle) == set(mine), f"{len(set(oracle) ^ set(mine))} message ids differ"
    differing = [k for k in oracle if (oracle[k][0], oracle[k][1], oracle[k][2], oracle[k][3]) != mine[k]]
    assert not differing, f"{len(differing)} requests differ in send time, size or model"
    # The figures sum the same requests, each credited through the timeline:
    # the roster holds no stored login, so no session is credited to its
    # owner. A span ends where every request sent before it is settled.
    timeline = ledger._timeline(roster)
    end = t0 - SETTLE_S - tokens._MAX_REQUEST_S
    spans, keys = [], []
    for slot, tag in roster.tags().items():
        for name, start in (("7d", t0 - 7 * 86400), ("5h", t0 - 5 * 3600)):
            spans.append(tokens.Span(tag, start, end=end)); keys.append((slot, name))
    counts = ledger.span_totals(spans, roster)
    for (slot, name), span, count in zip(keys, spans, counts):
        expect = [v for v in oracle.values() if span.start <= v[0] < end and timeline.at(v[0]) == span.tag]
        assert (count.sent, count.received) == (sum(v[1] for v in expect), sum(v[2] for v in expect)), (
            f"slot {slot} {name}: the figure and the recount differ")


# -- L2: resumable pieces equal one pass -------------------------------------


def test_l2_bounded_slices_equal_the_one_shot_read(tmp_path, ledger, roster, t0):
    backup = tmp_path / "pieces"
    log_path = _data_dir() / "claude-swap.log"
    slices, longest = 0, 0.0
    for _ in range(1500):  # a busy machine reads less per slice
        piece = tokens.Ledger(backup, config_dir=_claude_dir(), log_path=log_path, clock=lambda: t0)
        started = time.monotonic()
        piece.refresh(roster, deadline=time.monotonic() + 1.0, force=True)
        longest = max(longest, time.monotonic() - started)
        slices += 1
        if piece.coverage().complete:
            break
    print(f"\n{slices} slices of 1 s, longest {longest:.2f}s")
    assert piece.coverage().complete
    assert longest <= 1.0 + 1.5, "a 1 s slice ran more than 1.5 s over its deadline"
    # Claude Code keeps writing while both read, so only settled requests
    # and the folded hours (all older than that) are compared.
    assert _settled(piece, t0) == _settled(ledger, t0)
    assert piece._hours == ledger._hours
    assert piece._windows == ledger._windows and ledger._windows
    # Owners, starts and copies do not depend on where the slices cut the read.
    both = set(piece._sessions) & set(ledger._sessions)
    differ = [s for s in both if piece._sessions[s] != ledger._sessions[s]]
    assert not differ, f"{len(differ)} of {len(both)} sessions differ"
    copied = [m for m in _settled(ledger, t0) if piece._copies.get(m) != ledger._copies.get(m)]
    assert not copied, f"{len(copied)} settled requests differ in the sessions holding them"
    timeline = ledger._timeline(roster)
    since = t0 - 7 * 86400
    for tag in roster.tags().values():
        sums = [
            sum(v[1] for v in _settled(led, t0).values() if v[0] >= since and timeline.at(v[0]) == tag)
            for led in (piece, ledger)
        ]
        assert sums[0] == sums[1]


# -- L3: latency -------------------------------------------------------------


def _all_spans(roster, usage_rows, t0):
    spans = []
    for slot, tag in roster.tags().items():
        row = usage_rows[slot]
        slot_spans, _anchor = token_windows.account_spans(
            tag, row.get("lastGood"), row.get("fetchedAt"), None, None, t0
        )
        spans.extend(slot_spans.values())
    return spans


def test_l3_a_warm_refresh_and_all_figures_fit_the_budget(ledger, roster, usage_rows, t0):
    log_path = _data_dir() / "claude-swap.log"
    spans = _all_spans(roster, usage_rows, t0)
    timings = []
    for _ in range(5):
        started = time.monotonic()
        warm = tokens.Ledger(ledger.cache_path.parent.parent, config_dir=_claude_dir(), log_path=log_path)
        assert warm.cache_path == ledger.cache_path, "a ledger file of its own would be read cold"
        warm.refresh(roster, deadline=time.monotonic() + tokens.SCAN_BUDGET_S, force=True)
        warm.span_totals(spans, roster)
        timings.append(time.monotonic() - started)
    print(f"\nwarm load + forced refresh + {len(spans)} spans: p50 {statistics.median(timings):.2f}s max {max(timings):.2f}s")
    # Loading and saving grow with the raw rows, as the save reserve does.
    rows_s = tokens.SAVE_RESERVE_PER_REQUEST_S * len(warm._requests)
    assert statistics.median(timings) < 0.8 + rows_s
    assert max(timings) < 1.5 + rows_s
    started = time.monotonic()
    warm.refresh(roster)  # throttled: nothing to read
    assert time.monotonic() - started < 0.5


# -- L4: attribution against the server (report only) -------------------------


@pytest.mark.xfail(strict=False, reason="measures the switch-adoption gap; see docs/tokens.md")
def test_l4_credited_requests_agree_with_the_servers_windows(ledger, roster, usage_rows, t0):
    timeline = ledger._timeline(roster)
    tags = roster.tags()
    violations = []
    for slot, row in usage_rows.items():
        reading, fetched_at = row.get("lastGood"), row.get("fetchedAt")
        if not isinstance(reading, dict) or fetched_at is None or t0 - fetched_at > 600:
            continue
        five = reading.get("five_hour")
        if not isinstance(five, dict):
            continue
        credited = sorted(r.sent_ts for r in ledger._requests if timeline.at(r.sent_ts) == tags[slot])
        start = token_windows.window_start(five, token_windows.FIVE_HOUR_S, fetched_at, t0)
        if five.get("pct") == 0 and not five.get("resets_at"):
            inside = [ts for ts in credited if fetched_at - 5 * 3600 + 600 < ts <= fetched_at - 60]
            if inside:
                violations.append((slot, "closed 5h window", len(inside)))
        elif start is not None and five.get("resets_at"):
            first = next((ts for ts in credited if ts >= start), None)
            if first is not None and first >= start + 600:
                violations.append((slot, "first request after the window opened", round(first - start)))
    print("\nL4 violations (slot, kind, count or seconds):", violations or "none")
    assert not violations


# -- L5: nesting and partition ------------------------------------------------


def test_l5_windows_nest_and_every_token_lands_on_one_tag(ledger, roster, usage_rows, t0):
    for slot, tag in roster.tags().items():
        row = usage_rows[slot]
        spans, _anchor = token_windows.account_spans(tag, row.get("lastGood"), row.get("fetchedAt"), None, None, t0)
        counts = dict(zip(spans, ledger.span_totals(list(spans.values()), roster)))
        five, seven = counts.get("five_hour"), counts.get("seven_day")
        if five and seven and spans["five_hour"].start >= spans["seven_day"].start:
            assert five.sent <= seven.sent, f"slot {slot}: 5h exceeds 7d"
        for key, count in counts.items():
            if key.startswith("scoped:") and seven and spans[key].start >= spans["seven_day"].start:
                assert count.sent <= seven.sent, f"slot {slot}: {key} exceeds 7d"
        if seven and spans["period"].start <= spans["seven_day"].start:
            assert counts["period"].sent >= seven.sent, f"slot {slot}: period below 7d"
    since = t0 - 7 * 86400
    timeline = ledger._timeline(roster)
    seen_tags = {timeline.at(r.sent_ts) for r in ledger._requests if r.sent_ts >= since}
    partition = sum(c.sent for c in ledger.span_totals([tokens.Span(tag, since) for tag in seen_tags], roster))
    assert partition == sum(r.sent for r in ledger._requests if r.sent_ts >= since)


# -- L6: anchors (report) -------------------------------------------------------


def test_l6_report_which_slots_have_a_subscription_anchor(roster):
    plans_path = _data_dir() / "cache" / "subscription_plans.json"
    if not plans_path.exists():
        pytest.skip("no plan store")
    records = json.loads(plans_path.read_text(encoding="utf-8"))
    with_anchor = sum(1 for key in roster.slots.values() if subscription.billing_anchor(records.get(key)) is not None)
    print(f"\nslots with a subscription anchor: {with_anchor} of {len(roster.slots)}")


# -- L7: privacy ----------------------------------------------------------------


def test_l7_the_ledgers_and_readings_hold_no_email_or_path(ledger, usage_rows):
    # This test's ledger, and the files cswap keeps in the data folder's history/.
    kept = sorted(p for p in (_data_dir() / "history").glob("*") if p.is_file() and not p.name.startswith("."))
    for path in [ledger.cache_path, *kept]:
        text = path.read_text(encoding="utf-8", errors="replace")
        assert not any(row["email"] in text for row in usage_rows.values()), f"an email is in {path.name}"
        assert "/home/" not in text and "/Users/" not in text and "@" not in text, (
            f"a home path or an @ is in {path.name}")
    print(f"\nL7: this test's ledger and {len(kept)} files in history/")


# -- L8: switches the crediting does not follow (report) ------------------------


_SWITCH_LINE = re.compile(
    r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d+) - \w+ - Switched from account (\S+) to (\d+)\s*$"
)


def _switch_stamps(log_path: Path) -> set[str]:
    """Stamps of the ``Switched from`` lines in the log and its rotated copies."""
    stamps = set()
    for path in [log_path.with_name(f"{log_path.name}.{n}") for n in (3, 2, 1)] + [log_path]:
        try:
            with open(path, encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    match = _SWITCH_LINE.match(line.rstrip("\r\n"))
                    if match:
                        stamps.add(match.group(1))
        except OSError:
            continue
    return stamps


def _from_slot_owners(events, roster) -> dict[str, str]:
    """Stamp of each switch with a from-slot -> the identity that slot held
    then, by replaying the slot changes backwards from today's roster."""
    owners = dict(roster.tags())
    readded: dict[str, str] = {}  # email tag -> identity of a later add that carried it
    out: dict[str, str] = {}
    for e in sorted(events, key=lambda e: e.ts, reverse=True):
        if e.kind == "switch" and e.a is not None:
            out[e.stamp] = owners.get(e.a, "?")
        elif e.kind == "swap":
            owners[e.a], owners[e.b] = owners.get(e.b, "?"), owners.get(e.a, "?")
        elif e.kind == "move":
            owners[e.a] = owners.pop(e.b, "?")
        elif e.kind == "remove":
            owners[e.a] = readded.get(e.tag or "", "removed:" + (e.tag or ""))
        elif e.kind in ("add", "addlive"):
            if e.b and e.tag:
                readded[e.tag] = e.b
            owners.pop(e.a, None)
    return out


def _utc_days(start: float, end: float) -> str:
    days = [datetime.fromtimestamp(ts, tz=timezone.utc) for ts in (start, end)]
    first, last = (f"{day:%b} {day.day}" for day in days)
    return first if first == last else f"{first}>{last}"


def test_l8_report_switches_that_leave_another_account_than_the_credited_one(tmp_path, roster):
    log_path = _data_dir() / "claude-swap.log"
    led = tokens.Ledger(tmp_path, config_dir=tmp_path / "no-claude", log_path=log_path)
    led._ingest_events()  # the account changes only; no transcript is read
    stamps = _switch_stamps(log_path)
    switches = [e for e in led._events if e.kind == "switch" and e.stamp in stamps]
    assert switches, "no switch lines in the log"
    # Changes that make a slot live without a switch line: a plain add or
    # update of the login Claude Code is using, or a forced activation.
    changes = [
        (e.ts, e.a if e.kind == "addlive" else e.b)
        for e in led._events
        if e.kind in ("addlive", "update") or (e.kind == "switch" and e.stamp not in stamps)
    ]

    def count(pairs):
        """(pairs leaving another slot than the previous target, the UTC days
        of those with no change naming that slot in between)."""
        mismatched, flagged = 0, []
        for prev, nxt in pairs:
            if nxt.a is not None and nxt.a == prev.b:
                continue
            mismatched += 1
            if not any(prev.ts < ts < nxt.ts and slot == nxt.a for ts, slot in changes):
                flagged.append(_utc_days(prev.ts, nxt.ts))
        return mismatched, flagged

    pairs = list(zip(switches, switches[1:]))
    head = [pair for pair in pairs if not SWITCHES_UNTIL or pair[1].stamp <= SWITCHES_UNTIL]
    tail = [pair for pair in pairs if SWITCHES_UNTIL and pair[1].stamp > SWITCHES_UNTIL]
    for label, part in (("up to " + (SWITCHES_UNTIL or "the end"), head), ("after it", tail)):
        if part or label != "after it":
            mismatched, flagged = count(part)
            print(f"\nL8 switches {label}: {len(part)} pairs, {mismatched} leave another slot than the "
                  f"previous target, {len(flagged)} with no change naming it in between: "
                  f"{', '.join(flagged) or 'none'}")

    timeline = led._timeline(roster)
    owners = _from_slot_owners(led._events, roster)
    leaving = [e for e in switches if e.a is not None]
    differ = [e for e in leaving if timeline.at(e.ts - 0.001) != owners[e.stamp]]
    unknown = sum(
        1 for e in differ
        if {timeline.at(e.ts - 0.001), owners[e.stamp]} & {"?"}
        or any(tag.startswith("removed:") for tag in (timeline.at(e.ts - 0.001), owners[e.stamp]))
    )
    print(f"L8 identities: {len(leaving)} switches leave a slot, {len(differ)} leave another account "
          f"than the one credited just before ({unknown} involve an unknown or removed account)")


# -- L9: the takeover of A3's ledger and readings (install gate) -----------------


def _a3_rows(raw: dict) -> list[tokens._Request]:
    return [tokens._Request(*row) for row in raw["requests"] if tokens._valid_request(row)]


def _a3_events(raw: dict) -> list[tokens._Event]:
    """A3's account events as A3 loads and replays them, oldest first: an
    ``add`` event whose stamp and slot an ``addlive`` event also has is
    left out, as A3's own ``_build_timeline`` skips it."""
    events = [tokens._Event(*row) for row in raw["events"] if tokens._valid_event(row)]
    live = {(event.stamp, event.a) for event in events if event.kind == "addlive"}
    kept = [event for event in events if not (event.kind == "add" and (event.stamp, event.a) in live)]
    return sorted(kept, key=lambda e: e.ts)


def _a3_unsplit(raw: dict) -> tuple[dict[str, dict[str, list[int]]], bool]:
    """A3's unsplit hours, ``[sent, received]`` per identity and hour, as A3
    loads them: every damaged entry left out, and whether one was."""
    stored = raw.get("unsplit")
    unsplit: dict[str, dict[str, list[int]]] = {}
    lost = stored is not None and not isinstance(stored, dict)
    for tag, cells in (stored if isinstance(stored, dict) else {}).items():
        kept = {key: cell for key, cell in (cells if isinstance(cells, dict) else {}).items()
                if isinstance(key, str) and tokens._HOUR_KEY.fullmatch(key) and tokens._valid_counts(cell, 2)}
        lost = lost or not isinstance(cells, dict) or len(kept) < len(cells)
        if kept:
            unsplit[tag] = kept
    return unsplit, lost


def _a3_models_from(raw: dict) -> float:
    """``modelsFrom`` as A3 loads it: no earlier than the history start and
    the hour after the newest unsplit sum."""
    unsplit, _lost = _a3_unsplit(raw)
    return max(raw["modelsFrom"], raw["historyFrom"], tokens.Ledger._after_newest_hour(unsplit))


def _a3_hours_taken_over(raw: dict) -> dict:
    """A3's hourly sums per model with its unsplit hours added as cells of
    the model ``?``, sent as input and received as output (fork_adopt)."""
    hours, _lost = tokens._model_hours(raw["hours"])
    unsplit, _lost = _a3_unsplit(raw)
    for tag, cells in unsplit.items():
        for key, (sent, received) in cells.items():
            counts = hours.setdefault(tag, {}).setdefault(key, {}).setdefault("?", [0, 0, 0, 0])
            counts[0] += sent
            counts[3] += received
    return hours


def _a3_counts(raw: dict, spans: list[tokens.Span], roster: tokens.Roster) -> list[tokens.Count]:
    """What A3 sums over each span of its ledger, counted without the
    ledger's code: rows credited by the stored account changes, the hourly
    sums of the models a filter selects and the unsplit sums for a span
    without one, from the hour that holds the start up to the one that holds
    the end, and a filtered span that starts before modelsFrom incomplete."""
    timeline = tokens._build_timeline(_a3_events(raw), roster)
    by_tag: dict[str, list[tokens._Request]] = defaultdict(list)
    for request in _a3_rows(raw):
        by_tag[timeline.at(request.sent_ts)].append(request)
    hours, _lost = tokens._model_hours(raw["hours"])
    unsplit, _lost = _a3_unsplit(raw)
    models_from = _a3_models_from(raw)
    coverage = tokens.Coverage(raw["scannedAt"], raw["pendingUntil"], raw["pendingBytes"],
                               raw["historyFrom"], raw["ingestFrom"], models_from)
    counts = []
    for span in spans:
        count = tokens.Count()
        for request in by_tag.get(span.tag, ()):
            if (request.sent_ts >= span.start and (span.end is None or request.sent_ts < span.end)
                    and (span.fragment is None or span.fragment in (request.model or ""))):
                count.sent += request.sent
                count.received += request.output_tokens
        if span.start < raw["ingestFrom"]:
            low = tokens._hour_key(span.start)
            high = tokens._hour_key(span.end) if span.end is not None else None
            for key, models in (hours.get(span.tag) or {}).items():
                if key >= low and (high is None or key < high):
                    for model, (inp, read, write, out) in models.items():
                        if span.fragment is None or span.fragment in model:
                            count.sent += inp + read + write
                            count.received += out
            if span.fragment is None:
                for key, (sent, received) in (unsplit.get(span.tag) or {}).items():
                    if key >= low and (high is None or key < high):
                        count.sent += sent
                        count.received += received
            elif span.start < models_from:
                count.complete = False
        count.complete = count.complete and coverage.covers(span.start)
        counts.append(count)
    return counts


def _a3_totals(raw: dict, roster: tokens.Roster) -> dict[str, dict]:
    """A3's per-slot totals of every raw row, counted without the ledger's code."""
    timeline = tokens._build_timeline(_a3_events(raw), roster)
    slot_of = roster.slot_of()
    totals: dict[str, dict] = {}
    prompts: dict[str, set] = defaultdict(set)
    for request in _a3_rows(raw):
        account = slot_of.get(timeline.at(request.sent_ts), "?")
        row = totals.setdefault(account, dict.fromkeys(
            ("sent", "received", "calls", "prompts", "cache_read", "uncertain_calls", "uncertain_sent"), 0))
        row["sent"] += request.sent
        row["received"] += request.output_tokens
        row["calls"] += 1
        row["cache_read"] += request.cache_read
        if timeline.just_after_switch(request.sent_ts):
            row["uncertain_calls"] += 1
            row["uncertain_sent"] += request.sent
        prompts[account].add(request.prompt_key or f"{request.session}:0")
    for account, keys in prompts.items():
        totals[account]["prompts"] = len(keys)
    return totals


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _utc_day(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%MZ")


@pytest.mark.skipif(not SNAPSHOT, reason="opt-in: CSWAP_LIVE_SNAPSHOT")
def test_l9_a_snapshot_of_the_a3_ledger_taken_over_gives_the_same_totals_spans_coverage_and_windows(
    tmp_path, roster, usage_rows
):
    # (1) The snapshot and A3's readings, copied into a backup root of their own.
    root = tmp_path / "root"
    a3 = root / "cache" / fork_adopt.LEDGER_FILENAME
    a3.parent.mkdir(parents=True, mode=0o700)
    shutil.copyfile(Path(os.path.expanduser(SNAPSHOT)), a3)
    a3.chmod(0o600)
    a3_sha, mb = _sha256(a3), a3.stat().st_size / 1e6
    raw = json.loads(a3.read_bytes())
    assert raw["version"] == fork_adopt.LEDGER_VERSION and raw["historyFrom"] is not None
    assert raw["pendingUntil"] is None and raw["pendingBytes"] == 0, (
        "the snapshot was saved mid-read: copy it again once cswap list shows no lower bound")
    # A clean snapshot: a dropped entry would move historyFrom, and the figures with it.
    assert len(_a3_rows(raw)) == len(raw["requests"])
    assert not tokens._model_hours(raw["hours"])[1] and not _a3_unsplit(raw)[1]
    now = raw["scannedAt"]
    readings = _data_dir() / "cache" / fork_adopt.READINGS_DIRNAME
    if readings.is_dir():
        shutil.copytree(readings, root / "cache" / fork_adopt.READINGS_DIRNAME)

    # (2) Every span list and status ask for at the snapshot's time, each
    # identity's whole history, the model families from the model start on
    # and from an hour before it, and the history up to the fold line.
    plans_path = _data_dir() / "cache" / "subscription_plans.json"
    plans = json.loads(plans_path.read_text(encoding="utf-8")) if plans_path.exists() else {}
    billing_day = settings.load_token_settings(_data_dir()).billing_day
    spans: list[tokens.Span] = []
    for slot, tag in roster.tags().items():
        row = usage_rows[slot]
        slot_spans, _anchor = token_windows.account_spans(
            tag, row.get("lastGood"), row.get("fetchedAt"),
            subscription.billing_anchor(plans.get(roster.slots[slot])), billing_day, now,
        )
        spans.extend(slot_spans.values())
    timeline = tokens._build_timeline(_a3_events(raw), roster)
    rows = _a3_rows(raw)
    identities = sorted({timeline.at(r.sent_ts) for r in rows} | set(raw["hours"]) | set(raw.get("unsplit") or {}))
    models_from = _a3_models_from(raw)
    families = sorted({r.model.removeprefix("claude-").split("-")[0] for r in rows if r.model})
    for tag in identities:
        spans += [tokens.Span(tag, 0.0), tokens.Span(tag, raw["historyFrom"]),
                  tokens.Span(tag, raw["historyFrom"], end=raw["ingestFrom"])]
        spans += [tokens.Span(tag, start, family) for family in families
                  for start in (models_from - 3600, models_from, raw["ingestFrom"])]
    before = _a3_counts(raw, spans, roster)

    # (3) The first load of the default profile's ledger takes it over and
    # reads no transcript: every figure, total, the coverage and the windows
    # are A3's.
    started = time.monotonic()
    led = tokens.Ledger(root, config_dir=_claude_dir(), log_path=root / "no.log", clock=lambda: now)
    load_s = time.monotonic() - started
    assert led.cache_path == root / "history" / tokens.CACHE_FILENAME and led.cache_path.exists()
    assert led.span_totals(spans, roster) == before
    assert led.totals(0.0, roster) == _a3_totals(raw, roster)
    assert led.coverage() == tokens.Coverage(raw["scannedAt"], raw["pendingUntil"], raw["pendingBytes"],
                                             raw["historyFrom"], raw["ingestFrom"], models_from)
    assert led._windows == tokens._stored_windows(raw["windows"])
    assert led._hours == _a3_hours_taken_over(raw)
    # A3's readings, copied byte for byte.
    copied = root / "cache" / fork_adopt.READINGS_DIRNAME
    months = sorted(path.name for path in copied.glob("usage-*.jsonl")) if readings.is_dir() else []
    for name in months:
        assert (root / "history" / name).read_bytes() == (copied / name).read_bytes(), name
    if (copied / fork_adopt.READINGS_STATE_FILENAME).exists():
        assert (root / "history" / usage_readings.STATE_FILENAME).read_bytes() == (
            copied / fork_adopt.READINGS_STATE_FILENAME).read_bytes()

    # (4) The reads after the install, each within a command's budget, read
    # every transcript again. The clock keeps the fold line where A3 left
    # it, and the log adds no account change, so the settled rows, the
    # hours, the windows and every figure closed before the settle line
    # stay A3's, with no request counted twice.
    clock = raw["ingestFrom"] + tokens.RETENTION_S
    slices, longest, first_pending = 0, 0.0, None
    for _ in range(1500):  # a busy machine reads less per slice
        piece = tokens.Ledger(root, config_dir=_claude_dir(), log_path=root / "no.log", clock=lambda: clock)
        started = time.monotonic()
        piece.refresh(roster, deadline=time.monotonic() + tokens.SCAN_BUDGET_S, force=True)
        longest = max(longest, time.monotonic() - started)
        slices += 1
        if first_pending is None:
            first_pending = piece.coverage().pending_bytes
        if piece.coverage().complete:
            break
    assert piece.coverage().complete
    assert longest <= tokens.SCAN_BUDGET_S + 1.5, "a slice ran more than 1.5 s over its budget"
    after = piece.coverage()
    assert (after.history_from, after.ingest_from, after.models_from) == (
        raw["historyFrom"], raw["ingestFrom"], models_from)
    a3_settled = {r.msg_id: (r.sent_ts, r.sent, r.output_tokens, r.model)
                  for r in rows if r.msg_id and r.ts <= now - SETTLE_S}
    mine = _settled(piece, now)
    missing, extra = set(a3_settled) - set(mine), set(mine) - set(a3_settled)
    differ = [k for k in set(a3_settled) & set(mine) if a3_settled[k] != mine[k]]
    assert not (missing or extra or differ), (
        f"{len(missing)} rows missing, {len(extra)} more, {len(differ)} differ")
    unnamed = [r for r in piece._requests if not r.msg_id and r.ts <= now - SETTLE_S]
    assert len(unnamed) == sum(1 for r in rows if not r.msg_id and r.ts <= now - SETTLE_S)
    assert (piece._hours, piece._windows) == (led._hours, led._windows)
    end = now - SETTLE_S - tokens._MAX_REQUEST_S
    closed = [tokens.Span(s.tag, s.start, s.fragment, end if s.end is None else min(s.end, end))
              for s in spans if s.start < end]
    assert [(c.sent, c.received) for c in piece.span_totals(closed, roster)] == [
        (c.sent, c.received) for c in _a3_counts(raw, closed, roster)]
    assert _sha256(a3) == a3_sha

    # (5) Counts, dates and timings only.
    print(f"\nL9: {len(roster.slots)} slots, {len(spans)} spans, {len(rows)} rows, "
          f"{sum(len(c) for c in led._hours.values())} model cells, "
          f"{sum(len(c) for c in _a3_unsplit(raw)[0].values())} unsplit hours taken as model ?, "
          f"{sum(len(w) for w in led._windows.values())} windows, {len(months)} reading months; "
          f"historyFrom {_utc_day(raw['historyFrom'])}, modelsFrom {_utc_day(models_from)}, "
          f"ingestFrom {_utc_day(raw['ingestFrom'])}; {mb:.1f} MB taken over in {load_s:.2f}s; "
          f"read again in {slices} slices of {tokens.SCAN_BUDGET_S:.0f} s "
          f"({(first_pending or 0) / 1e6:.0f} MB still unread after the first), longest {longest:.2f}s")


# -- L10: the previous billing period, recounted --------------------------------


def test_l10_the_previous_period_matches_a_recount_inside_the_transcript_window(ledger, roster, t0):
    plans_path = _data_dir() / "cache" / "subscription_plans.json"
    plans = json.loads(plans_path.read_text(encoding="utf-8")) if plans_path.exists() else {}
    billing_day = settings.load_token_settings(_data_dir()).billing_day
    history = ledger._history_from
    oracle = _oracle_requests(ledger, t0, since=history)
    timeline = ledger._timeline(roster)
    slots, spans = [], []
    for slot, tag in roster.tags().items():
        before, start, _anchor = token_windows.period_bounds(
            subscription.billing_anchor(plans.get(roster.slots[slot])), billing_day, t0
        )
        low = max(before, history)
        if low >= start or start > t0 - SETTLE_S:
            continue  # nothing of it inside the window, or it ended too recently to be settled
        slots.append((slot, tag, before, start, low))
        spans += [tokens.Span(tag, low, end=start), tokens.Span(tag, before, end=start),
                  tokens.Span(tag, start), tokens.Span(tag, before)]
    assert slots, "no previous period reaches into the transcript window"
    counts = ledger.span_totals(spans, roster)
    whole_periods = 0
    for k, (slot, tag, before, start, low) in enumerate(slots):
        inside, previous, current, since = counts[4 * k: 4 * k + 4]
        recount = [(v[1], v[2]) for v in oracle.values() if low <= v[0] < start and timeline.at(v[0]) == tag]
        assert (inside.sent, inside.received) == (sum(r[0] for r in recount), sum(r[1] for r in recount)), (
            f"slot {slot}: the ledger and the recount differ")
        assert previous.complete == (before >= history), f"slot {slot}: complete"
        assert (previous.sent + current.sent, previous.received + current.received) == (
            since.sent, since.received), f"slot {slot}: the two periods do not add up"
        whole_periods += before >= history
    print(f"\nL10: {len(slots)} of {len(roster.slots)} slots have a previous period inside the transcript "
          f"window ({whole_periods} wholly inside); {sum(c.sent for c in counts[0::4])} tokens sent there, "
          f"recounted equal")


# -- L11: sessions on their own login (report) ------------------------------------


def test_l11_report_what_crediting_run_sessions_by_their_owner_changes(ledger, roster):
    from claude_swap.switcher import _stored_logins

    sequence = _data_dir() / "sequence.json"
    if not sequence.exists():
        pytest.skip("no sequence.json")
    logins = _stored_logins(json.loads(sequence.read_text(encoding="utf-8")))
    with_logins = tokens.Roster(roster.slots, roster.active, logins)
    timeline = ledger._timeline(roster)
    pinned, _starts = ledger._pins(with_logins, timeline, dict(ledger._sessions))
    owned = sum(1 for meta in ledger._sessions.values() if meta[tokens._OWNER_ACCOUNT] is not None)
    credit = ledger._crediting(with_logins)[1]
    moved = [r for r in ledger._requests if credit(r)[0] != timeline.at(r.sent_ts)]
    # With the stored logins, every raw request still lands on exactly one identity.
    tags = {credit(r)[0] for r in ledger._requests}
    spans = [tokens.Span(tag, ledger._ingest_from) for tag in tags]
    assert sum(c.sent for c in ledger.span_totals(spans, with_logins)) == sum(r.sent for r in ledger._requests)
    print(f"\nL11: {len(logins)} stored logins; {len(ledger._sessions)} sessions, {owned} name an owner, "
          f"{len(pinned)} credited to it; {len(moved)} of {len(ledger._requests)} raw requests "
          f"({sum(r.sent for r in moved)} tokens sent) leave the account the log names")


# -- L12: the graph's sums ------------------------------------------------------


@pytest.fixture(scope="module")
def graph_roster(roster) -> tokens.Roster:
    """The module's roster with the stored logins of ``sequence.json``, as
    ``switcher.token_roster`` builds the graph's: a ``cswap run`` session is
    credited to the account it ran as. No login without the file."""
    from claude_swap.switcher import _stored_logins

    sequence = _data_dir() / "sequence.json"
    logins = _stored_logins(json.loads(sequence.read_text(encoding="utf-8"))) if sequence.exists() else {}
    return tokens.Roster(roster.slots, roster.active, logins)


@pytest.fixture(scope="module")
def graph_read(tmp_path_factory, graph_roster, t0) -> tokens.Ledger:
    """One unbounded read of every transcript, as the module's, credited
    with the stored logins, so its folds credit as cswap's do. It folds with
    no recorded reset, so the 5-hour windows it stores are those the
    requests open by themselves; then it reads the data folder's recorded
    resets for the views, as the ledger of ``tokens.ledger_for`` does."""
    backup = tmp_path_factory.mktemp("graph-read")
    led = tokens.Ledger(
        backup, config_dir=_claude_dir(), log_path=_data_dir() / "claude-swap.log", clock=lambda: t0
    )
    started = time.monotonic()
    led.refresh(graph_roster, force=True)
    print(f"\nread with {len(graph_roster.logins)} stored logins: {time.monotonic() - started:.1f}s")
    assert led.coverage().complete
    led._five_hour_resets = functools.partial(usage_readings.five_hour_resets, _data_dir())
    return led


@pytest.fixture(scope="module")
def kept(tmp_path_factory, t0) -> tokens.Ledger:
    """A copy of the ledger cswap keeps for these transcripts in the data
    folder's ``history/``, loaded in a backup root of its own with the clock
    at ``t0`` and the data folder's recorded 5-hour resets, as
    ``tokens.ledger_for`` loads it. Never refreshed: it reads no transcript
    and writes nothing.

    cswap names it as ``tokens._ledger_names`` does: ``tokens.<hash of the
    projects folder>.json`` under another ``CLAUDE_CONFIG_DIR``, else
    ``tokens.json``. This module makes every folder the default profile's,
    so both names are looked for, the hashed one first, and the copy takes
    the name the module's ledgers use. Skips when neither exists, and when
    the one found names no transcript of this folder, as the default
    profile's ``tokens.json`` does when these transcripts are another
    ``CLAUDE_CONFIG_DIR``'s that cswap has kept no ledger for.
    """
    projects = Path(os.path.realpath(_claude_dir() / "projects"))
    stem = tokens.CACHE_FILENAME.removesuffix(".json")
    names = [f"{stem}.{tokens._file_key(projects)}.json", tokens.CACHE_FILENAME]
    found = [_data_dir() / "history" / name for name in names if (_data_dir() / "history" / name).is_file()]
    if not found:
        pytest.skip(f"no kept ledger: neither history/{names[0]} nor history/{names[1]}")
    root = tmp_path_factory.mktemp("kept")
    target = root / "history" / tokens._ledger_names(projects)[0]
    target.parent.mkdir(mode=0o700)
    # The copy keeps the last save's time, which a dropped row moves historyFrom to.
    shutil.copy2(found[0], target)
    target.chmod(0o600)
    led = tokens.Ledger(
        root, config_dir=_claude_dir(), log_path=root / "no.log", clock=lambda: t0,
        five_hour_resets=functools.partial(usage_readings.five_hour_resets, _data_dir()),
    )
    if led._foreign or not target.exists():
        pytest.skip("the kept ledger is of a layout this build does not read")
    assert led.cache_path == target
    if not {tokens._file_key(path) for path in projects.rglob("*.jsonl")} & set(led._files):
        pytest.skip(f"history/{found[0].name} names no transcript of this folder")
    return led


@pytest.fixture(scope="module")
def kept_unread(kept) -> tokens.Ledger:
    """The kept ledger as if a transcript last written two days after its
    fold line were still unread (``pendingUntil``, ``pendingBytes``) and no
    recorded reset placed a 5-hour window, so each one after its stored
    windows is rebuilt from requests: the graph's rules for a window while a
    file is unread meet real windows of every kind. The kept ledger's own
    ``pendingUntil`` is not kept: saved during a read, it can lie after
    every rebuilt window, and no window would start after the unread file.
    The copy is the graph's and its oracles' alike, so it claims nothing of
    the real read."""
    led = copy.copy(kept)
    led._pending_until = kept._ingest_from + 2 * 86400
    led._pending_bytes = max(kept._pending_bytes, 1)
    led._five_hour_resets = None
    return led


# The ledger each test of L12 to L14 runs on, by the name in its id.
_LEDGERS = {"one-shot": "graph_read", "kept": "kept", "unread": "kept_unread"}


def _plan_records(roster: tokens.Roster) -> dict[str, dict]:
    """Slot -> its stored plan record, where that is valid, as the graph reads them."""
    path = _data_dir() / "cache" / subscription.PLAN_FILENAME
    stored = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    if not isinstance(stored, dict):
        stored = {}
    return {
        slot: stored[key] for slot, key in roster.slots.items() if subscription.valid_record(stored.get(key))
    }


def _stored_reading(row: dict) -> tuple[dict | None, float | None]:
    """A usage.json row's last good reading and when it was taken, as
    ``UsageStore.entries`` reads them."""
    usage, fetched_at = row.get("lastGood"), row.get("fetchedAt")
    return (usage if isinstance(usage, dict) else None,
            fetched_at if isinstance(fetched_at, (int, float)) else None)


def _reset_second(resets_at: object) -> float | None:
    """A reading's ``resets_at`` to the second, None when it names none."""
    reset = parse_reset_ts(resets_at) if isinstance(resets_at, str) else None
    return float(round(reset)) if reset is not None else None


def _five_hour_ends(roster: tokens.Roster, usage_rows: dict[str, dict]) -> dict[str, list[float]]:
    """Tag -> the reset its stored reading's 5-hour window names (none when
    it names none), for each tag whose reading has that window: what the
    graph checks a rebuild by besides the recorded resets."""
    ends = {}
    for slot, tag in roster.tags().items():
        usage, _fetched_at = _stored_reading(usage_rows[slot])
        window = usage.get("five_hour") if usage is not None else None
        if isinstance(window, dict):
            resets_at = window.get("resets_at")
            reset = parse_reset_ts(resets_at) if isinstance(resets_at, str) else None
            ends[tag] = [reset] if reset is not None else []
    return ends


def _graph(
    led: tokens.Ledger, roster: tokens.Roster, usage_rows: dict[str, dict], t0: float
) -> tuple[dict, dict]:
    """Slot -> its rows as ``cswap tokens --graph`` builds them from ``led``
    at ``t0`` (``switcher.token_graph``), and tag -> the 5-hour windows the
    ledger placed and whether its rebuilt ones are confirmed."""
    coverage, tags = led.coverage(), roster.tags()
    plans = _plan_records(roster)
    billing_day = settings.load_token_settings(_data_dir()).billing_day
    history = led.history(roster, set(tags.values()))
    ends = _five_hour_ends(roster, usage_rows)
    five_hour = led.five_hour_history(
        {tag: history[tag][0] for tag in ends}, ends, usage_readings.first_row_at(_data_dir()), t0
    )
    series = {}
    for slot, tag in tags.items():
        usage, fetched_at = _stored_reading(usage_rows[slot])
        past, confirmed = five_hour.get(tag, ((), False))
        series[slot] = token_series.account_series(
            token_series.TokenIndex(*history[tag], coverage.ingest_from), usage, fetched_at,
            subscription.billing_anchor(plans.get(slot)), billing_day, coverage, t0,
            five_hour_past=past, rebuild_confirmed=confirmed,
        )
    return series, five_hour


def _graph_complete(
    count_complete: bool,
    start: float,
    end: float,
    fragment: str | None,
    coverage: tokens.Coverage,
    rebuilt: bool = False,
) -> bool:
    """The graph's ``complete`` for a window from ``start`` to ``end`` whose
    span ``span_totals`` calls ``count_complete``, by the rule
    ``token_series`` documents ("Complete"): span_totals' once every file is
    read. While one is not, a window that ended by the fold line is complete
    from the history start on (a per-model one from ``modelsFrom`` on), and
    a 5-hour window ``rebuilt`` from requests that starts at or after the
    line is not."""
    if coverage.complete:
        return count_complete
    if end <= coverage.ingest_from:
        return (
            coverage.scanned_at is not None
            and coverage.history_from is not None
            and start >= coverage.history_from
            and (fragment is None
                 or (coverage.models_from is not None and start >= coverage.models_from))
        )
    return count_complete and not (rebuilt and start >= coverage.ingest_from)


def _floor(coverage: tokens.Coverage, now: float) -> float:
    """Where a row of the graph reaches back to without ``--weeks``: the
    history start, else the fold line of a first read, else ``now``, never
    before the hourly sums the ledger keeps nor after ``now``."""
    if coverage.history_from is not None:
        start = coverage.history_from
    else:
        start = coverage.ingest_from if coverage.ingest_from > 0 else now
    return min(now, max(start, now - tokens.HISTORY_S))


class _Recount:
    """Each identity's tokens summed from the ledger's raw rows and hourly
    sums, credited as ``Ledger.span_totals`` credits them, without the code
    that builds the graph or the quota."""

    def __init__(self, led: tokens.Ledger, roster: tokens.Roster):
        credit = led._crediting(roster)[1]
        rows: dict[str, list] = defaultdict(list)
        for request in led._requests:
            rows[credit(request)[0]].append(request)
        self._rows = {tag: sorted(listed, key=lambda r: r.sent_ts) for tag, listed in rows.items()}
        self._times = {tag: [r.sent_ts for r in listed] for tag, listed in self._rows.items()}
        self._cells: dict[str, dict[int, dict]] = {}
        for tag, cells in led._hours.items():
            by_hour = self._cells[tag] = {}
            for key, models in cells.items():
                try:
                    hour = datetime.strptime(key, "%Y-%m-%dT%H").replace(tzinfo=timezone.utc)
                except ValueError:
                    continue  # a day its month lacks: no hour holds it
                by_hour[int(hour.timestamp())] = models
        self._ingest_from = led._ingest_from

    def window(
        self, tag: str, start: float, end: float, fragment: str | None = None
    ) -> tuple[int, int, int, int]:
        """``(input, cache read, cache write, output)`` of the requests sent
        from ``start`` to before ``end`` and, when ``start`` is before the fold
        line, of the hourly sums from the hour that holds ``start`` up to the
        one that holds ``end``, of the models whose id contains ``fragment``
        when one is given."""
        sums = [0, 0, 0, 0]
        rows, times = self._rows.get(tag, []), self._times.get(tag, [])
        for r in rows[bisect.bisect_left(times, start):bisect.bisect_left(times, end)]:
            if fragment is None or fragment in (r.model or ""):
                for i, n in enumerate((r.input_tokens, r.cache_read, r.cache_write, r.output_tokens)):
                    sums[i] += n
        if start < self._ingest_from:
            cells = self._cells.get(tag, {})
            for hour in range(math.floor(start / 3600) * 3600, math.floor(end / 3600) * 3600, 3600):
                for model, counts in (cells.get(hour) or {}).items():
                    if fragment is None or fragment in model:
                        for i, n in enumerate(counts):
                            sums[i] += n
        return sums[0], sums[1], sums[2], sums[3]


def _placed_by_readings(led: tokens.Ledger, tag: str, resets: list[float]) -> list[tuple[int, int]]:
    """The 5-hour windows recorded ``resets`` place after ``tag``'s stored
    ones (tokens.py, "Past 5-hour windows"): each reset whose window opens
    at or after both the fold line and the end of the last stored window
    (the history start without one), less each that overlaps the one before
    it."""
    stored = led._windows.get(tag) or []
    chain = stored[-1].end if stored else None
    if chain is not None and (led._history_from is None or chain < led._history_from):
        chain = None
    since = max(led._ingest_from, chain if chain is not None else led._history_from or 0.0)
    placed: list[tuple[int, int]] = []
    for end in sorted({int(round(reset)) for reset in resets}):
        if end - tokens.FIVE_HOUR_S >= since and (not placed or end - tokens.FIVE_HOUR_S >= placed[-1][1]):
            placed.append((end - tokens.FIVE_HOUR_S, end))
    return placed


def _shape_errors(
    slot: str,
    account: token_series.AccountSeries,
    usage: dict | None,
    placed: list[tuple],
    by_readings: list[tuple[int, int]],
    floor: float,
    now: float,
) -> list[str]:
    """What is wrong with the shape of one account's rows, none when right:
    rows other than the stored reading names (billing, 7d, each per-model
    window, 5h); billing or weekly windows with a gap, off their schedule,
    that miss the floor or the running window; a 5-hour row other than the
    windows ``placed`` that end after the floor, those the reading's running
    window replaces left out, then that window; or one without a window a
    recorded reset places (``by_readings``)."""
    errors = []
    usage = usage if isinstance(usage, dict) else {}
    scoped = [w for w in usage.get("scoped") or () if isinstance(w, dict) and isinstance(w.get("name"), str)]
    labels = ["billing"] + (["7d"] if isinstance(usage.get("seven_day"), dict) else [])
    labels += [w["name"] for w in scoped] + (["5h"] if isinstance(usage.get("five_hour"), dict) else [])
    if [row.label for row in account.rows()] != labels:
        errors.append(f"slot {slot}: rows {[row.label for row in account.rows()]}, the reading names {labels}")

    def runs_on(windows: tuple, length: float | None = None, anchor: float | None = None) -> bool:
        return (
            bool(windows)
            and all(a.end == b.start for a, b in zip(windows, windows[1:]))
            and windows[0].start <= floor < windows[0].end
            and windows[-1].current and windows[-1].start <= now < windows[-1].end
            and all(length is None or w.end - w.start == length for w in windows)
            and all(anchor is None or (w.end - anchor) % token_series.WEEK_S == 0 for w in windows)
        )

    billing = account.billing.windows
    if not runs_on(billing) or any(w.start % 3600 or w.end % 3600 for w in billing):
        errors.append(f"slot {slot}: billing periods")
    weekly = [(account.seven_day, usage.get("seven_day"))] if account.seven_day is not None else []
    for row, window in [*weekly, *zip(account.scoped, scoped)]:
        anchor = _reset_second(window.get("resets_at"))
        if not (runs_on(row.windows, token_series.WEEK_S, anchor) if anchor is not None else not row.windows):
            errors.append(f"slot {slot}: {row.label} weeks")
    five = usage.get("five_hour")
    if isinstance(five, dict) and account.five_hour is not None:
        reset = _reset_second(five.get("resets_at"))
        running = (reset - tokens.FIVE_HOUR_S, reset) if reset is not None and reset > now else None
        want = [tuple(w) for w in placed if w[1] > floor]
        if running is not None:
            want = [w for w in want if w[1] <= running[0]]
        windows = account.five_hour.windows
        got = [(w.start, w.end, w.sent, w.received, w.cache_read, w.cache_write, w.approximate) for w in windows]
        if running is None:
            right = got == want
        else:
            right = got[:-1] == want and bool(windows) and (
                windows[-1].start, windows[-1].end, windows[-1].current, windows[-1].approximate
            ) == (*running, True, False)
        if not right:
            errors.append(f"slot {slot}: 5h windows")
        drawn = {(w.start, w.end) for w in windows if not w.approximate}
        missing = [
            w for w in by_readings
            if w[1] > floor and (running is None or w[1] <= running[0]) and w not in drawn
        ]
        if missing:
            errors.append(f"slot {slot}: {len(missing)} 5h windows recorded resets place are not drawn")
    return errors


@pytest.mark.parametrize("which", ["one-shot", "kept", "unread"])
def test_l12_each_window_of_the_graph_sums_what_span_totals_sums(
    which, graph_roster, usage_rows, t0, request
):
    led = request.getfixturevalue(_LEDGERS[which])
    coverage, tags = led.coverage(), graph_roster.tags()
    started = time.monotonic()
    series, five_hour = _graph(led, graph_roster, usage_rows, t0)
    graph_s = time.monotonic() - started
    floor = _floor(coverage, t0)
    # The resets five_hour_history places windows by.
    recorded = led._five_hour_resets(led._ingest_from, t0) if led._five_hour_resets is not None else {}
    stored = {tag: {(w.start, w.end) for w in led._windows.get(tag, ())} for tag in tags.values()}
    spans, compared, kinds, shapes = [], [], Counter(), []
    folded = 0
    for slot, account in series.items():
        tag = tags[slot]
        usage, _fetched_at = _stored_reading(usage_rows[slot])
        shapes += _shape_errors(
            slot, account, usage, five_hour.get(tag, ((), False))[0],
            _placed_by_readings(led, tag, recorded.get(tag, [])), floor, t0,
        )
        for row in account.rows():
            kind = ("billing" if row is account.billing else "7d" if row is account.seven_day
                    else "5h" if row is account.five_hour else "per-model")
            fragment = token_windows.model_fragment(row.label) if kind == "per-model" else None
            for window in row.windows:
                if kind == "5h" and (window.start, window.end) in stored[tag]:
                    # A fold summed it request by request, where a span before
                    # the fold line sums whole hours.
                    folded += 1
                    continue
                spans.append(tokens.Span(tag, window.start, fragment, window.end))
                compared.append((slot, kind, fragment, window))
                kinds[kind] += 1
    started = time.monotonic()
    counts = led.span_totals(spans, graph_roster)
    totals_s = time.monotonic() - started
    recount = _Recount(led, graph_roster)
    differ, recounted = Counter(), Counter()
    not_final = 0
    for (slot, kind, fragment, window), count in zip(compared, counts):
        complete = _graph_complete(
            count.complete, window.start, window.end, fragment, coverage, window.approximate
        )
        if (window.sent, window.received, window.complete) != (count.sent, count.received, complete):
            differ[(slot, kind)] += 1
        # Complete by span_totals, and not by the last clause of _graph_complete.
        not_final += (not coverage.complete and count.complete and window.approximate
                      and window.start >= coverage.ingest_from)
        inp, read, write, out = recount.window(tags[slot], window.start, window.end, fragment)
        sums = (window.sent, window.received, window.cache_read, window.cache_write)
        if sums != (inp + read + write, out, read, write):
            recounted[(slot, kind)] += 1
    rebuilt = sum(1 for _slot, _kind, _fragment, window in compared if window.approximate)
    counted = ", ".join(f"{kind} {kinds[kind]}" for kind in ("billing", "7d", "per-model", "5h"))
    print(f"\nL12 {which}: {len(series)} slots, {len(spans)} windows of the graph against "
          f"span_totals and a recount ({counted}; {rebuilt} 5h windows rebuilt from requests, {not_final} of "
          f"them complete by span_totals but not final while a file is unread), {folded} 5h "
          f"windows stored by a fold left out: {sum(differ.values())} differ from span_totals, "
          f"{sum(recounted.values())} from the recount, {len(shapes)} rows out of shape; rows built in "
          f"{graph_s:.2f}s, span_totals in {totals_s:.2f}s")
    assert spans, "the graph has no window"
    assert not shapes, f"rows out of shape: {shapes}"
    assert not differ, f"windows that differ from span_totals, by slot and row: {sorted(differ.items())}"
    assert not recounted, f"windows that differ from the recount, by slot and row: {sorted(recounted.items())}"
    # The unread copy checks that a rebuilt 5h window is not final while a file is unread,
    # which off Windows only a window that starts after that file shows (Coverage.covers).
    assert which != "unread" or not_final or sys.platform == "win32", (
        "no 5h window rebuilt from requests starts after the unread file: the rule went unchecked")


# -- L13: the quota weeks (report) ----------------------------------------------


def _week_state(week: token_quota.Week) -> str:
    """How a week counts: ``counted``, the cause it is not counted in full,
    or ``blank`` without a reading from 20 to 99 %."""
    if week.value is not None:
        return "counted"
    return week.cause or "blank"


def _scoped_window(usage: dict | None, name: str) -> dict:
    """The stored reading's first per-model window called ``name``, empty
    when it names none."""
    windows = (usage or {}).get("scoped") or ()
    return next((w for w in windows if isinstance(w, dict) and w.get("name") == name), {})


def _quota_points(recorded, usage: dict | None, name: str, fetched_at: float | None, now: float) -> list:
    """A per-model window's readings as the quota takes them (token_quota,
    "Weeks"): the recorded ones and, while its reset lies ahead, the stored
    reading, taken when it was fetched."""
    points = list(recorded)
    window = _scoped_window(usage, name)
    pct, reset = window.get("pct"), _reset_second(window.get("resets_at"))
    if (isinstance(pct, (int, float)) and not isinstance(pct, bool) and reset is not None and reset > now
            and fetched_at is not None):
        points.append(usage_readings.Point(fetched_at, float(pct), reset))
    return points


def _rule_c(points: list, closed: bool, ingest_from: float) -> tuple[int | None, float | None]:
    """The whole percent a week's figure is taken at and the moment it is cut
    at, from the week's readings by the rules token_quota documents ("Which
    reading"), without its code. Of the readings up to the first whose whole
    percent is below an earlier one's: the highest whole percent from 20 to
    99 with a moment to cut at, which is the first reading that shows it
    while the week runs and that reading is not before the fold line, else
    the first whole hour from that reading to the last that shows it; else
    the highest of them with no moment; else neither."""
    usable, top = [], -math.inf
    for point in sorted(points, key=lambda point: point.ts):
        if math.floor(point.pct) < top:
            break
        top = math.floor(point.pct)
        usable.append(point)
    shown: dict[int, tuple[float, float]] = {}
    for point in usable:
        whole = math.floor(point.pct)
        if 20 <= whole <= 99:
            shown[whole] = (shown.get(whole, (point.ts,))[0], point.ts)
    for whole in sorted(shown, reverse=True):
        first, last = shown[whole]
        if not closed and first >= ingest_from:
            return whole, first
        hour = math.ceil(first / 3600) * 3600
        if hour <= last:
            return whole, float(hour)
    return (max(shown), None) if shown else (None, None)


def _quota_summary(values: list[float]) -> tuple[float | None, float | None, float | None]:
    """A row's median, last and change from its closed weeks counted above 0,
    oldest first (token_quota, "Counted in full")."""
    if not values:
        return None, None, None
    before = values[:-1]
    change = values[-1] / statistics.median(before) - 1 if len(before) >= 3 else None
    return statistics.median(values), values[-1], change


def _spread(medians: list[float]) -> str:
    """How far one plan's account medians lie apart: the largest less the
    smallest, against their median."""
    if len(medians) < 2:
        return "n/a"
    return f"{(max(medians) - min(medians)) / statistics.median(medians):.1%}"


@pytest.mark.parametrize("which", ["kept", "unread"])
def test_l13_report_the_quota_weeks_and_how_far_each_plan_s_medians_spread(
    which, graph_roster, usage_rows, t0, request
):
    readings_from = usage_readings.first_row_at(_data_dir())
    if readings_from is None:
        pytest.skip("no usage readings recorded")
    led = request.getfixturevalue(_LEDGERS[which])
    coverage, tags = led.coverage(), graph_roster.tags()
    # The readings switcher.token_quota reads, here all of them: no read budget.
    since = max(readings_from, t0 - token_series.MAX_WEEKS * token_series.WEEK_S)
    points, complete_from = usage_readings.scoped_points(_data_dir(), since - token_series.WEEK_S, t0)
    plans = _plan_records(graph_roster)
    history = led.history(graph_roster, set(tags.values()))
    accounts = {}
    for slot in sorted(tags, key=int):
        usage, fetched_at = _stored_reading(usage_rows[slot])
        index = token_series.TokenIndex(*history[tags[slot]], coverage.ingest_from)
        accounts[int(slot)] = token_quota.Account(
            int(slot), tags[slot], plans.get(slot), usage, fetched_at, index
        )
    blocks = token_quota.blocks(list(accounts.values()), points, coverage, t0, since, complete_from)

    # Each week again, by the documented rules: its readings, the percent and
    # the cut, whether its sum is final (span_totals and the graph's rule)
    # and the figure under the weights 1, 1.25, 0.1 and 5 from a recount.
    recount = _Recount(led, graph_roster)
    cuts, spans = {}, []
    for block in blocks:
        fragment = token_windows.model_fragment(block.name)
        for row in block.rows:
            account = accounts[row.number]
            own = _quota_points(points.get((account.tag, block.name), ()), account.usage, block.name,
                                account.fetched_at, t0)
            for k, week in enumerate(row.weeks):
                mine = [p for p in own
                        if p.ts < p.reset and abs(week.end - p.reset) <= usage_readings.RESET_TOLERANCE_S]
                pct, at = _rule_c(mine, not week.current, coverage.ingest_from)
                cuts[(block.name, row.number, k)] = (pct, at, len(spans) if at is not None else None)
                if at is not None:
                    spans.append(tokens.Span(account.tag, math.floor(week.start / 3600) * 3600, fragment, at))
    finals = led.span_totals(spans, graph_roster)

    lines = [f"L13 {which}: readings from {_utc_day(readings_from)}, {sum(map(len, points.values()))} of "
             f"them of a per-model window; weeks from the one that holds {_utc_day(since)}; {len(blocks)} "
             f"per-model windows"]
    wrong: Counter = Counter()
    for block in blocks:
        fragment = token_windows.model_fragment(block.name)
        fable = "fable" in fragment
        medians: dict[str | None, tuple[list[float], list[float]]] = defaultdict(lambda: ([], []))
        for row in block.rows:
            account = accounts[row.number]
            # The weeks follow the reading's schedule, else the newest recorded reset's.
            recorded = points.get((account.tag, block.name), ())
            anchor = _reset_second(_scoped_window(account.usage, block.name).get("resets_at"))
            if anchor is None and recorded:
                anchor = float(round(max(point.reset for point in recorded)))
            weeks = row.weeks
            if not (
                weeks and anchor is not None
                and all(a.end == b.start for a, b in zip(weeks, weeks[1:]))
                and all(w.end - w.start == token_series.WEEK_S and (w.end - anchor) % token_series.WEEK_S == 0
                        for w in weeks)
                and weeks[0].start <= since < weeks[0].end and weeks[-1].current
            ):
                wrong[(row.number, block.name, "weeks")] += 1
            values, priced_values = [], []
            for k, week in enumerate(row.weeks):
                pct, at, i = cuts[(block.name, row.number, k)]
                begin = math.floor(week.start / 3600) * 3600
                value = priced = None
                if week.start < complete_from:
                    pct = at = None
                    cause = token_quota.LATE
                elif pct is None:
                    cause = None
                elif at is None:
                    cause = token_quota.UNCUT
                elif not _graph_complete(finals[i].complete, begin, at, fragment, coverage):
                    before = (coverage.history_from is None or begin < coverage.history_from
                              or (begin < coverage.ingest_from
                                  and (coverage.models_from is None or begin < coverage.models_from)))
                    cause = token_quota.BEFORE if before else token_quota.UNREAD
                else:
                    cause = None
                    inp, read, write, out = recount.window(account.tag, begin, at, fragment)
                    value = (inp + 1.25 * write + 0.1 * read + 5 * out) * 100 / pct
                    priced = (inp + 1.25 * write + 0.025 * read + 5 * out) * 100 / pct
                    if not week.current and value > 0:
                        values.append(value)
                        priced_values.append(priced)
                if (week.pct, week.at, week.value is None, week.cause) != (pct, at, value is None, cause) or (
                    value is not None and week.value != pytest.approx(value)
                ):
                    wrong[(row.number, block.name)] += 1
            if not all(
                (a is None and b is None) or (a is not None and b is not None and a == pytest.approx(b))
                for a, b in zip((row.median, row.last, row.change), _quota_summary(values))
            ):
                wrong[(row.number, block.name, "summary")] += 1
            states = Counter(_week_state(week) for week in row.weeks if not week.current)
            nothing = sum(1 for week in row.weeks if not week.current and week.value == 0)
            running = next((_week_state(week) for week in row.weeks if week.current), "none")
            # Each recorded reading by the week it joins (token_quota, "Weeks").
            joined = after = earlier = off = 0
            for point in recorded:
                if point.ts >= point.reset:
                    after += 1
                elif any(abs(week.end - point.reset) <= usage_readings.RESET_TOLERANCE_S for week in row.weeks):
                    joined += 1
                elif row.weeks and point.reset < row.weeks[0].start + usage_readings.RESET_TOLERANCE_S:
                    earlier += 1
                else:
                    off += 1
            counts = [f"{states['counted']} counted" + (f" ({nothing} with nothing sent)" if nothing else "")]
            causes = ("blank", token_quota.BEFORE, token_quota.UNREAD, token_quota.UNCUT, token_quota.LATE)
            counts += [f"{states[state]} {state}" for state in causes if states[state]]
            line = (f"L13 {which} {block.name} slot {row.number} ({row.plan or 'no plan record'}"
                    f"{', marked ?' if row.marked else ''}): {sum(states.values())} closed weeks: "
                    f"{', '.join(counts)}; the running week {running}; readings: {joined} in a week, "
                    f"{earlier} of an earlier week, {after} taken at or after their reset, "
                    f"{off} off the weeks' schedule")
            if row.median is not None:
                medians[row.plan][0].append(row.median)
                line += f"; median {tokens.human(row.median)}"
                if fable and priced_values:
                    median = statistics.median(priced_values)
                    medians[row.plan][1].append(median)
                    line += f", {tokens.human(median)} with Fable cache reads at 0.025"
            lines.append(line)
        for plan, (standard, priced) in medians.items():
            lines.append(f"L13 {which} {block.name} {plan or 'no plan record'}: {len(standard)} accounts with "
                         f"a median, spread {_spread(standard)} under the standard weights"
                         + (f", {_spread(priced)} with Fable cache reads at 0.025" if fable else ""))
    lines.append(f"L13 {which}: {sum(wrong.values())} weeks or rows differ from the documented rules")
    print("\n" + "\n".join(lines))
    assert not wrong, f"weeks and rows that differ from the documented rules: {sorted(wrong.items())}"


# -- L14: rebuilt 5-hour windows against the recorded resets (report) -----------


def _reset_checks(windows: list, resets: list[float]) -> tuple[int, int, list[float], int]:
    """``resets`` set against 5-hour ``windows`` rebuilt from requests
    alone, counted anew by the rules of ``tokens.rebuild_confirmed``: the
    checks made, the checks passed, how far the nearest window ends from the
    reset of each check that failed (positive when after it), and the resets
    no window reaches. A window reaches a reset when it overlaps the reset's
    window by more than ``tokens.REBUILD_MATCH_S``, and passes the check when
    it ends that close to the reset; a reset that close to the one checked
    before it is that one read again."""
    match = tokens.REBUILD_MATCH_S
    checks = passed = unreached = 0
    off: list[float] = []
    checked = previous = None
    for end in sorted({float(round(reset)) for reset in resets}):
        again = previous is not None and end - previous <= match
        previous = end
        if checked is not None and end - checked <= match:
            continue
        near = [w.end - end for w in windows
                if w.start < end - match and w.end > end - tokens.FIVE_HOUR_S + match]
        if not near:
            unreached += not again
            continue
        checked = end
        checks += 1
        offset = min(near, key=abs)
        if abs(offset) <= match:
            passed += 1
        else:
            off.append(offset)
    return checks, passed, off, unreached


def _failed(offsets: list[float]) -> str:
    """The failed checks by how far, and which way, the nearest rebuilt
    window ends from the reset."""
    buckets = Counter(
        ("<=10m" if abs(o) <= 600 else "<=1h" if abs(o) <= 3600 else ">1h") + (" after" if o > 0 else " before")
        for o in offsets
    )
    return ", ".join(f"{n} {bucket}" for bucket, n in sorted(buckets.items()))


def _confirmed(first: float, now: float, checks: int, passed: int) -> bool:
    """The gate's verdict (``tokens.rebuild_confirmed``) from an account's
    checks and when the readings begin."""
    return first <= now - tokens.REBUILD_RECORDED_S and checks >= tokens.REBUILD_MIN_CHECKS and passed == checks


@pytest.mark.parametrize("which", ["one-shot", "kept"])
def test_l14_report_how_close_rebuilt_5h_windows_end_to_the_recorded_resets(
    which, graph_roster, usage_rows, t0, request
):
    first = usage_readings.first_row_at(_data_dir())
    if first is None:
        pytest.skip("no usage readings recorded")
    led = request.getfixturevalue(_LEDGERS[which])
    tags = graph_roster.tags()
    history = led.history(graph_roster, set(tags.values()))
    ends = _five_hour_ends(graph_roster, usage_rows)
    gate = led.five_hour_history({tag: history[tag][0] for tag in ends}, ends, first, t0)
    # The gate checks the resets recorded since the fold line and the stored reading's.
    recorded = usage_readings.five_hour_resets(_data_dir(), led._ingest_from, t0)
    # Folds that placed no window by a recorded reset stored the windows the
    # requests open by themselves, back to the history start.
    alone = not any(window.source == "observed" for windows in led._windows.values() for window in windows)
    every = usage_readings.five_hour_resets(_data_dir(), led._history_from or 0.0, t0) if alone else {}
    lines, confirmed = [], 0
    for slot, tag in sorted(tags.items(), key=lambda item: int(item[0])):
        tail = led._windows_after_stored(tag, history[tag][0], (), math.inf, math.inf)
        rebuilt = led._windows.get(tag, []) + tail if alone else tail
        assert all(w.end - w.start == tokens.FIVE_HOUR_S for w in rebuilt), (
            f"slot {slot}: a window not 5 h long")
        assert all(a.end <= b.start for a, b in zip(rebuilt, rebuilt[1:])), (
            f"slot {slot}: rebuilt windows overlap")
        parts = []
        if alone:
            checks, passed, off, unreached = _reset_checks(rebuilt, every.get(tag, []))
            parts.append(f"since the history start {len(rebuilt)} rebuilt windows, {checks} checks, {passed} "
                         f"passed{', failed ' + _failed(off) if off else ''}, {unreached} resets out of reach")
        if tag in ends:
            resets = [*recorded.get(tag, []), *ends[tag]]
            checks, passed, off, _unreached = _reset_checks(tail, resets)
            # The gate decides only once every transcript is read (tokens.Ledger.five_hour_history).
            verdict = led.coverage().complete and _confirmed(first, t0, checks, passed)
            assert verdict == gate[tag][1], f"slot {slot}: the gate's verdict is not that of its checks"
            # The checks counted are the gate's own: over the resets up to each
            # one, with readings old enough, it decides as they do.
            aged = min(first, t0 - tokens.REBUILD_RECORDED_S)
            ordered = sorted({float(round(reset)) for reset in resets})
            differ = [
                k for k in range(1, len(ordered) + 1)
                if tokens.rebuild_confirmed(tail, ordered[:k], aged, t0)
                != _confirmed(aged, t0, *_reset_checks(tail, ordered[:k])[:2])
            ]
            assert not differ, f"slot {slot}: the gate decides otherwise than its checks {len(differ)} times"
            confirmed += verdict
            parts.append(f"the gate {len(tail)} windows since the fold line, {checks} checks, {passed} passed"
                         f"{', failed ' + _failed(off) if off else ''}: {'' if verdict else 'not '}confirmed"
                         f"{'' if led.coverage().complete else ' (transcripts unread)'}")
        else:
            parts.append("no 5h reading, no gate")
        lines.append(f"L14 {which} slot {slot}: " + "; ".join(parts))
    print(f"\nL14 {which}: requests credited with {len(graph_roster.logins)} stored logins; readings from "
          f"{_utc_day(first)}, {(t0 - first) / 86400:.1f} days back; the gate wants "
          f"{tokens.REBUILD_RECORDED_S / 86400:.0f} days and {tokens.REBUILD_MIN_CHECKS} checks; {confirmed} of "
          f"{len(ends)} accounts with a 5h reading confirmed\n" + "\n".join(lines))
