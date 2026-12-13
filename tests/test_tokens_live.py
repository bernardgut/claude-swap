"""Token figures checked against this computer's real Claude Code transcripts.

Opt-in and never part of CI: run with

    CSWAP_LIVE_TOKENS=1 CSWAP_LIVE_CLAUDE_DIR=~/.claude \\
    CSWAP_LIVE_DATA_DIR=~/.local/share/claude-swap uv run pytest tests/test_tokens_live.py -n 0 -v -s

L9 runs only with ``CSWAP_LIVE_SNAPSHOT`` set to a copy of a version 3
``tokens_ledger.json``.

The real paths come from the environment only; nothing here falls back to
the home directory, so the suite's temporary-home isolation stays intact.
They are read and never written: every ledger built here lives under the
test's temporary directory, and the conftest guard refuses writes anywhere
near the real store. Output names slots, counts, sums and dates; never an
email, a path or any transcript content. The roster comes from
``cache/usage.json`` (the rows carry an email and organization id);
``sequence.json`` is not read.
"""

from __future__ import annotations

import bisect
import hashlib
import json
import os
import re
import shutil
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import pytest

from claude_swap import settings, subscription, token_windows, tokens

LIVE = os.environ.get("CSWAP_LIVE_TOKENS") == "1"
CLAUDE_DIR = os.environ.get("CSWAP_LIVE_CLAUDE_DIR", "")
DATA_DIR = os.environ.get("CSWAP_LIVE_DATA_DIR", "")
# Optional log stamp (YYYY-MM-DD HH:MM:SS,mmm) where L8 splits its count.
SWITCHES_UNTIL = os.environ.get("CSWAP_LIVE_SWITCHES_UNTIL", "")
# Optional copy of a version 3 tokens_ledger.json for L9.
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
    projects = Path(os.path.realpath(_claude_dir())) / "projects"
    found: dict[str, list] = {}
    for path in projects.rglob("*.jsonl"):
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
    # The per-span sums follow from the same requests through the timeline.
    timeline = ledger._timeline(roster)
    spans, keys = [], []
    for slot, tag in roster.tags().items():
        for name, start in (("7d", t0 - 7 * 86400), ("5h", t0 - 5 * 3600)):
            spans.append(tokens.Span(tag, start)); keys.append((slot, name))
    counts = ledger.span_totals(spans, roster)
    for (slot, name), span, count in zip(keys, spans, counts):
        expect_sent = sum(v[1] for k, v in oracle.items() if v[0] >= span.start and timeline.at(v[0]) == span.tag)
        settled_sent = sum(r.sent for r in ledger._requests if r.msg_id in oracle and r.sent_ts >= span.start and timeline.at(r.sent_ts) == span.tag)
        assert expect_sent == settled_sent, f"slot {slot} {name}: oracle {expect_sent} vs ledger {settled_sent}"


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


def test_l7_the_live_cache_holds_no_email_or_path(ledger, usage_rows):
    cached = ledger.cache_path.read_text(encoding="utf-8")
    assert not any(row["email"] in cached for row in usage_rows.values()), "an email is in the cache"
    assert str(Path.home()) not in cached and "/home/" not in cached and "@" not in cached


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


# -- L9: the move to the fork's file and the first fold (install gate) -----------


def _v3_totals(raw: dict, spans: list[tokens.Span], roster: tokens.Roster) -> list[tokens.Count]:
    """What the version 3 build summed over each span of a version 3 file:
    rows credited by its stored account changes, its hourly sums for a span
    without a model filter that starts before ingestFrom, and such a span
    with a filter incomplete. A span's end leaves out the rows sent at or
    after it and the hours from the one that holds it, as span_totals does."""
    events = sorted((tokens._Event(*row) for row in raw["events"]), key=lambda e: e.ts)
    timeline = tokens._build_timeline(events, roster)
    by_tag: dict[str, list[tokens._Request]] = {}
    for row in raw["requests"]:
        request = tokens._Request(*row)
        by_tag.setdefault(timeline.at(request.sent_ts), []).append(request)
    coverage = tokens.Coverage(raw["scannedAt"], raw["pendingUntil"], raw["pendingBytes"],
                               raw["historyFrom"], raw["ingestFrom"])
    counts = []
    for span in spans:
        count = tokens.Count()
        for request in by_tag.get(span.tag, ()):
            if (request.sent_ts >= span.start and (span.end is None or request.sent_ts < span.end)
                    and (span.fragment is None or span.fragment in (request.model or ""))):
                count.sent += request.sent
                count.received += request.output_tokens
        if span.start < raw["ingestFrom"]:
            if span.fragment is not None:
                count.complete = False
            else:
                start_key = tokens._hour_key(span.start)
                end_key = tokens._hour_key(span.end) if span.end is not None else None
                for key, (sent, received) in (raw["hours"].get(span.tag) or {}).items():
                    if key >= start_key and (end_key is None or key < end_key):
                        count.sent += sent
                        count.received += received
        count.complete = count.complete and coverage.covers(span.start)
        counts.append(count)
    return counts


def _sum_into(models: dict, request: tokens._Request) -> None:
    """Add a request's four counts under its model, as a recount of the ledger's sums."""
    counts = models.setdefault(request.model or "?", [0, 0, 0, 0])
    counts[0] += request.input_tokens
    counts[1] += request.cache_read
    counts[2] += request.cache_write
    counts[3] += request.output_tokens


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.skipif(not SNAPSHOT, reason="opt-in: CSWAP_LIVE_SNAPSHOT")
def test_l9_the_move_to_the_fork_file_and_the_first_fold_keep_every_figure(tmp_path, roster, usage_rows):
    # (1) The snapshot, copied; its scan time is the frozen clock.
    cache = tmp_path / "cache"
    cache.mkdir(mode=0o700)
    legacy = cache / tokens.LEGACY_CACHE_FILENAME
    shutil.copyfile(Path(os.path.expanduser(SNAPSHOT)), legacy)
    legacy.chmod(0o600)
    legacy_sha = _sha256(legacy)
    mb_before = legacy.stat().st_size / 1e6
    raw = json.loads(legacy.read_bytes())
    assert raw["version"] == 3 and raw["historyFrom"] is not None
    now = raw["scannedAt"]

    # (2) Every span list and status ask for, and each identity's whole history.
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
    events = sorted((tokens._Event(*row) for row in raw["events"]), key=lambda e: e.ts)
    timeline = tokens._build_timeline(events, roster)
    credited: dict[str, list[tokens._Request]] = {}
    for row in raw["requests"]:
        request = tokens._Request(*row)
        credited.setdefault(timeline.at(request.sent_ts), []).append(request)
    identities = set(credited) | set(raw["hours"])
    for tag in sorted(identities):
        spans += [tokens.Span(tag, 0.0), tokens.Span(tag, raw["historyFrom"])]
    # Each model family from the fold line on, which the folded hours must keep apart.
    families = sorted({r.model.removeprefix("claude-").split("-")[0] for rows in credited.values() for r in rows if r.model})
    for tag in sorted(credited):
        spans += [tokens.Span(tag, raw["ingestFrom"], family) for family in families]

    # (3) What the version 3 build showed.
    before = _v3_totals(raw, spans, roster)

    # (4) The first load moves the ledger over without changing a figure.
    started = time.monotonic()
    led = tokens.Ledger(tmp_path, config_dir=tmp_path / "no-claude", log_path=tmp_path / "no.log",
                        clock=lambda: now)
    load_s = time.monotonic() - started
    assert led.span_totals(spans, roster) == before
    coverage = led.coverage()
    assert (coverage.scanned_at, coverage.pending_until, coverage.pending_bytes, coverage.history_from,
            coverage.ingest_from) == (raw["scannedAt"], raw["pendingUntil"], raw["pendingBytes"],
                                      raw["historyFrom"], raw["ingestFrom"])
    assert coverage.models_from == max(raw["ingestFrom"], raw["historyFrom"])

    # (5) The first fold at eight days, the save and a reload change none either.
    started = time.monotonic()
    led._fold(now, roster)
    fold_s = time.monotonic() - started
    started = time.monotonic()
    assert led._save_cache()
    save_s = time.monotonic() - started
    assert led.span_totals(spans, roster) == before
    reloaded = tokens.Ledger(tmp_path, config_dir=tmp_path / "no-claude", log_path=tmp_path / "no.log",
                             clock=lambda: now)
    assert reloaded.span_totals(spans, roster) == before
    after = reloaded.coverage()
    assert after.history_from == raw["historyFrom"]
    assert after.models_from == coverage.models_from
    assert after.ingest_from == tokens._floor_hour(now - tokens.RETENTION_S)
    assert _sha256(legacy) == legacy_sha

    # (6) Nothing is counted twice, and the hours keep their order.
    whole = reloaded.span_totals([tokens.Span(tag, 0.0) for tag in sorted(identities)], roster)
    assert sum(count.sent for count in whole) == (
        sum(tokens._Request(*row).sent for row in raw["requests"])
        + sum(cell[0] for cells in raw["hours"].values() for cell in cells.values())
    )
    ids = [request.msg_id for request in reloaded._requests if request.msg_id]
    assert len(ids) == len(set(ids))
    unsplit = [key for cells in reloaded._unsplit.values() for key in cells]
    by_model = [key for cells in reloaded._hours.values() for key in cells]
    models_key, ingest_key = tokens._hour_key(after.models_from), tokens._hour_key(after.ingest_from)
    assert all(key < models_key for key in unsplit)
    assert all(models_key <= key < ingest_key for key in by_model)
    # The folded hours hold each folded request's four counts under its model,
    # recounted here without the ledger's code.
    folded: dict[str, dict] = {}
    for tag, rows in credited.items():
        for r in rows:
            if r.sent_ts < after.ingest_from:
                hour = time.strftime("%Y-%m-%dT%H", time.gmtime(r.sent_ts))
                _sum_into(folded.setdefault(tag, {}).setdefault(hour, {}), r)
    assert reloaded._hours == folded
    # Each window: five hours long, opening at the ten-minute floor of its
    # first request or where the window before it reset, holding exactly the
    # requests of its account sent inside it; a series starts at a request
    # that follows five quiet hours.
    for tag, windows in reloaded._windows.items():
        assert all(a.end <= b.start for a, b in zip(windows, windows[1:]))
        assert windows[0].start >= raw["ingestFrom"]
        rows = sorted(credited.get(tag, ()), key=lambda r: r.sent_ts)
        times = [r.sent_ts for r in rows]
        before_end = None
        for window in windows:
            assert window.end - window.start == tokens.FIVE_HOUR_S and window.source == "rebuilt"
            inside = rows[bisect.bisect_left(times, window.start):bisect.bisect_left(times, window.end)]
            assert inside
            recount: dict[str, list[int]] = {}
            for r in inside:
                _sum_into(recount, r)
            assert window.models == recount
            first = inside[0].sent_ts
            assert window.start == max(int(first // 600 * 600), before_end or 0)
            if before_end is None:
                earlier = times[:bisect.bisect_left(times, first)]
                if earlier:
                    assert first - earlier[-1] >= tokens.FIVE_HOUR_S
                else:
                    assert first - tokens.FIVE_HOUR_S >= raw["historyFrom"]
                    stretch = range(int(first - tokens.FIVE_HOUR_S) // 3600 * 3600, int(min(first, raw["ingestFrom"])), 3600)
                    hours = {time.strftime("%Y-%m-%dT%H", time.gmtime(h)) for h in stretch}
                    assert not hours & set(raw["hours"].get(tag, {}))
            before_end = window.end

    # (7) Counts and timings only.
    print(f"\nL9: {len(roster.slots)} slots, {len(spans)} spans, {len(raw['requests'])} rows, "
          f"{len(raw['requests']) - len(reloaded._requests)} folded, {len(by_model)} model cells, "
          f"{len(unsplit)} unsplit cells, {sum(len(w) for w in reloaded._windows.values())} windows; "
          f"load {load_s:.2f}s, fold {fold_s:.2f}s, save {save_s:.2f}s; "
          f"{mb_before:.1f} MB -> {reloaded.cache_path.stat().st_size / 1e6:.1f} MB")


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
