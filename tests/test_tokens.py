"""Token counts read from Claude Code transcripts (tokens.py).

Transcripts are written to a temporary directory in the shape Claude Code
2.1.287 writes them. Nothing here reads a real ~/.claude.
"""

import itertools
import json
import os
import sys
import threading
import time
from datetime import datetime, timezone

import pytest

from claude_swap import subscription, tokens
from claude_swap.locking import FileLock

DAY = 86400
# Today's roster for most tests: three slots, slot 1 live.
ROSTER = tokens.Roster({"1": "one@x\n", "2": "two@x\n", "3": "three@x\n"}, active="1")


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat().replace("+00:00", "Z")


def _user(ts, text="hello", **extra):
    return {"type": "user", "timestamp": _iso(ts), "cwd": "/home/x/myproject",
            "message": {"role": "user", "content": text}, **extra}


def _reply(ts, msg_id, *, inp=10, cache_read=0, cache_write=0, out=5, model="claude-opus-5-5"):
    return {"type": "assistant", "timestamp": _iso(ts), "message": {
        "id": msg_id, "model": model, "content": [{"type": "text", "text": "secret reply"}],
        "usage": {"input_tokens": inp, "cache_read_input_tokens": cache_read,
                  "cache_creation_input_tokens": cache_write, "output_tokens": out}}}


def _tool_result(ts):
    """A "user" record that carries a tool's output back to the model.

    It is not a prompt, but it is what triggers the next request, so its
    time is that request's send time.
    """
    return {"type": "user", "timestamp": _iso(ts),
            "message": {"role": "user", "content": [{"type": "tool_result", "content": "x"}]}}


def _retry(ts, retry_in_ms):
    """The ``system`` record Claude Code writes before it retries a request."""
    return {"type": "system", "subtype": "api_error", "timestamp": _iso(ts),
            "retryInMs": retry_in_ms, "retryAttempt": 1, "maxRetries": 10}


def _stamp(ts):
    stamp = datetime.fromtimestamp(ts)
    return f"{stamp:%Y-%m-%d %H:%M:%S},{stamp.microsecond // 1000:03d} - INFO - "


def _switch_line(ts, from_slot, to_slot):
    """One claude-swap.log line, stamped the way logging_config stamps it (local time, ms)."""
    return f"{_stamp(ts)}Switched from account {from_slot} to {to_slot}\n"


def _log_switches(backup, *switches, name="claude-swap.log"):
    """Write ``(ts, from, to)`` switches to the log (or a rotated copy of it)."""
    (backup / name).write_text(
        "".join(_switch_line(*sw) for sw in switches), encoding="utf-8"
    )


def _log_lines(backup, *lines, name="claude-swap.log"):
    """Write ``(ts, message)`` log lines of any kind."""
    (backup / name).write_text(
        "".join(f"{_stamp(ts)}{message}\n" for ts, message in lines), encoding="utf-8"
    )


@pytest.fixture(autouse=True)
def _utc():
    """Pin the local zone to UTC: log stamps are local times, and a stamp in
    the hour a daylight-saving change repeats reads as its first occurrence."""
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
def env(tmp_path):
    backup = tmp_path / "cswap"
    backup.mkdir()
    config = tmp_path / "claude"
    project = config / "projects" / "-home-x-myproject"
    project.mkdir(parents=True)
    return backup, config, project


def _write(path, records, mode="w"):
    with open(path, mode, encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, separators=(",", ":")) + "\n")


def _ledger(backup, config, roster=ROSTER, **kwargs):
    ledger = tokens.Ledger(backup, config_dir=config, **kwargs)
    ledger.refresh(roster, force=True)
    return ledger


def test_groups_requests_under_their_prompt(env):
    backup, config, project = env
    now = time.time()
    _write(project / "sess1.jsonl", [
        _user(now - 100, "first"),
        _reply(now - 99, "m1", inp=100, cache_read=900, out=10),
        _reply(now - 98, "m2", inp=50, cache_read=1000, cache_write=50, out=20),
        _user(now - 50, "second"),
        _reply(now - 49, "m3", inp=5, out=1),
    ])
    prompts = _ledger(backup, config).prompts()
    assert [p.calls for p in prompts] == [2, 1]
    first = prompts[0]
    assert first.sent == 100 + 900 + 50 + 1000 + 50
    assert first.received == 30
    assert first.cache_read == 1900
    assert first.peak_context == 1100
    assert first.project == "myproject"
    assert first.models == {"claude-opus-5-5": 2}


def test_repeated_message_id_is_counted_once(env):
    # One response split over several content-block records repeats its usage.
    backup, config, project = env
    now = time.time()
    _write(project / "s.jsonl", [_user(now - 10), _reply(now - 9, "m1"), _reply(now - 9, "m1")])
    assert _ledger(backup, config).prompts()[0].calls == 1


def test_non_prompts_do_not_start_a_prompt(env):
    backup, config, project = env
    now = time.time()
    tool_result = {"type": "user", "timestamp": _iso(now - 8),
                   "message": {"content": [{"type": "tool_result", "content": "x"}]}}
    _write(project / "s.jsonl", [
        _user(now - 10),
        _reply(now - 9, "m1"),
        tool_result,
        _user(now - 7, isMeta=True),
        _reply(now - 6, "m2"),
    ])
    prompts = _ledger(backup, config).prompts()
    assert len(prompts) == 1 and prompts[0].calls == 2


def test_synthetic_records_are_skipped(env):
    backup, config, project = env
    now = time.time()
    _write(project / "s.jsonl", [_user(now - 10), _reply(now - 9, "m1", model="<synthetic>")])
    assert _ledger(backup, config).prompts() == []


def _reply_with(ts, **message):
    """A reply whose ``message`` has some fields replaced."""
    record = _reply(ts, "m0")
    record["message"].update(message)
    return record


@pytest.mark.parametrize("make", [
    lambda ts: {**_reply(ts, "m0"), "message": "not an object"},
    lambda ts: _reply_with(ts, id=["m0"]),
    lambda ts: _reply_with(ts, model={"name": "opus"}),
    lambda ts: _reply_with(ts, usage={"input_tokens": "many", "output_tokens": 5}),
    lambda ts: _reply_with(ts, usage={"input_tokens": 10, "output_tokens": [5]}),
    lambda ts: _reply_with(ts, usage={"input_tokens": -3, "output_tokens": 5}),
    lambda ts: _reply_with(ts, usage={"input_tokens": 10**400, "output_tokens": 5}),
    lambda ts: {**_user(ts), "message": "not an object"},
    lambda ts: {**_user(ts), "message": {"content": [{"type": ["text"]}]}},
], ids=["message", "id", "model", "count-text", "count-list", "count-negative", "count-huge",
        "user-message", "block-type"])
def test_a_record_of_an_unexpected_shape_is_skipped_and_later_refreshes_go_on(env, make):
    backup, config, project = env
    now = time.time()
    _write(project / "s.jsonl", [make(now - 20), _user(now - 10), _reply(now - 9, "m1", inp=7)])
    ledger = _ledger(backup, config)
    assert [(p.calls, p.sent) for p in ledger.prompts()] == [(1, 7)]
    assert ledger.coverage().complete
    _write(project / "s.jsonl", [_user(now - 5), _reply(now - 4, "m2", inp=3)], mode="a")
    ledger.refresh(ROSTER, force=True)
    again = tokens.Ledger(backup, config_dir=config)
    assert [(p.calls, p.sent) for p in again.prompts(roster=ROSTER)] == [(1, 7), (1, 3)]


def test_a_line_nested_deeper_than_the_parser_goes_is_skipped(env):
    backup, config, project = env
    now = time.time()
    deep = '{"type":"user","x":' + "[" * 100_000 + "]" * 100_000 + "}\n"
    assert len(deep) < 250_000  # sized before it is written
    (project / "s.jsonl").write_text(deep, encoding="utf-8")
    _write(project / "s.jsonl", [_user(now - 10), _reply(now - 9, "m1", inp=7)], mode="a")
    assert [(p.calls, p.sent) for p in _ledger(backup, config).prompts()] == [(1, 7)]


def test_a_time_the_platform_cannot_convert_is_no_time(monkeypatch):
    # datetime.timestamp() may raise OverflowError or OSError far from now on
    # platforms with a narrow mktime; Linux converts these, hence the stand-in.
    class _Unconvertible(datetime):
        def timestamp(self):
            raise OverflowError("date value out of range")

        @classmethod
        def fromisoformat(cls, value):
            return cls(1, 1, 1)

    monkeypatch.setattr(tokens, "datetime", _Unconvertible)
    assert tokens._parse_iso_timestamp("0001-01-01T00:00:00Z") is None


def test_subagent_requests_join_the_parent_prompt(env):
    backup, config, project = env
    now = time.time()
    _write(project / "sess1.jsonl", [_user(now - 100), _reply(now - 99, "m1")])
    sub = project / "sess1" / "subagents"
    sub.mkdir(parents=True)
    _write(sub / "agent-a.jsonl", [_user(now - 98, "do a thing"), _reply(now - 97, "s1")])
    prompts = _ledger(backup, config).prompts()
    assert len(prompts) == 1
    assert prompts[0].calls == 2


def test_workflow_agent_files_join_the_parent_prompt(env):
    # Workflow runs write deeper: <session>/subagents/workflows/<run>/<agent>.jsonl.
    # Any file below the session's directory is one of its subagents.
    backup, config, project = env
    now = time.time()
    _write(project / "sess1.jsonl", [_user(now - 100), _reply(now - 99, "m1")])
    run = project / "sess1" / "subagents" / "workflows" / "wf_1"
    run.mkdir(parents=True)
    _write(run / "agent-a.jsonl", [
        _user(now - 98, "do a thing", isSidechain=True), _reply(now - 97, "s1"),
    ])
    [prompt] = _ledger(backup, config).prompts()
    assert prompt.key == "sess1:1" and prompt.calls == 2


def test_incremental_read_and_partial_line(env):
    backup, config, project = env
    now = time.time()
    path = project / "s.jsonl"
    _write(path, [_user(now - 10), _reply(now - 9, "m1")])
    ledger = _ledger(backup, config)
    # A half-written line is left for later, then completed.
    line = json.dumps(_reply(now - 8, "m2"), separators=(",", ":"))
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(line[:20])
    ledger.refresh(ROSTER, force=True)
    assert ledger.prompts()[0].calls == 1
    assert ledger.coverage().complete  # a tail being written is not "unread"
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(line[20:] + "\n")
    ledger.refresh(ROSTER, force=True)
    assert ledger.prompts()[0].calls == 2


def test_an_old_unterminated_tail_is_skipped(env):
    # A crash can leave a file ending without a newline. Once it is older
    # than a request could take, it is stepped over instead of re-read.
    backup, config, project = env
    now = time.time()
    path = project / "s.jsonl"
    _write(path, [_user(now - 10), _reply(now - 9, "m1")])
    with open(path, "ab") as fh:
        fh.write(b"\x00" * 50)
    old = now - tokens._MAX_REQUEST_S - 60
    os.utime(path, (old, old))
    ledger = _ledger(backup, config)
    [info] = ledger._files.values()
    assert info["off"] == path.stat().st_size
    assert ledger.prompts()[0].calls == 1


def test_cache_survives_a_restart(env):
    backup, config, project = env
    now = time.time()
    _write(project / "s.jsonl", [_user(now - 10), _reply(now - 9, "m1", inp=42)])
    _ledger(backup, config)
    reloaded = tokens.Ledger(backup, config_dir=config)  # no refresh: cache only
    assert reloaded.prompts()[0].sent == 42


def test_no_text_or_path_is_stored(env):
    backup, config, project = env
    now = time.time()
    _log_lines(backup, (now - 20, "Removed account 3: zebra@removed.example"),
               (now - 19, "Added account 3: zebra@added.example (org: personal)"))
    _write(project / "s.jsonl", [_user(now - 10, "zebra-prompt-text"), _reply(now - 9, "m1")])
    _ledger(backup, config)
    cached = (backup / "cache" / tokens.CACHE_FILENAME).read_text()
    # Neither the prompt nor the reply ("secret reply" in _reply).
    assert "zebra-prompt-text" not in cached and "secret" not in cached
    # The cwd is reduced to its folder name ("myproject").
    assert "/home/x" not in cached
    # No transcript path either: not the config dir (on macOS a tmp path under
    # /private/var, on a real machine the home directory), and not Claude
    # Code's project folder, which spells out the cwd ("-home-x-myproject").
    assert str(config) not in cached
    assert project.name not in cached
    # No email: not the roster's, not one from a log line.
    assert "@" not in cached


def test_a_session_started_in_the_home_directory_shows_as_tilde(env, monkeypatch):
    # The folder name of $HOME is the user name, which must not be stored.
    backup, config, project = env
    monkeypatch.setenv("HOME", "/home/zebrauser")
    now = time.time()
    _write(project / "s.jsonl", [
        {**_user(now - 10), "cwd": "/home/zebrauser"}, _reply(now - 9, "m1"),
    ])
    assert _ledger(backup, config).prompts()[0].project == "~"
    assert "zebrauser" not in (backup / "cache" / tokens.CACHE_FILENAME).read_text()


def test_requests_are_credited_to_the_account_active_at_the_time(env):
    backup, config, project = env
    base = time.time() - 1000
    switch_at = datetime.fromtimestamp(base + 500).strftime("%Y-%m-%d %H:%M:%S")
    (backup / "claude-swap.log").write_text(
        f"{switch_at},000 - INFO - Switched from account 1 to 2\n", encoding="utf-8"
    )
    _write(project / "s.jsonl", [
        _user(base + 100), _reply(base + 101, "m1"),
        _user(base + 700), _reply(base + 701, "m2"),
    ])
    ledger = _ledger(backup, config)
    assert [p.account for p in ledger.prompts()] == ["1", "2"]
    assert set(ledger.totals(0)) == {"1", "2"}


def test_without_any_switch_the_live_slot_pays(env):
    backup, config, project = env
    now = time.time()
    _write(project / "s.jsonl", [_user(now - 10), _reply(now - 9, "m1")])
    roster = tokens.Roster({"1": "one@x\n", "2": "two@x\n"}, active="2")
    assert set(_ledger(backup, config, roster).totals(0, roster)) == {"2"}


@pytest.mark.parametrize("line, roster, paid", [
    ("Moved slot: 1 (a@x) -> 4", tokens.Roster({"4": "one@x\n", "2": "two@x\n"}, active="4"), "4"),
    ("Swapped slots: 1 (a@x) <-> 2 (b@x)", tokens.Roster({"1": "one@x\n", "2": "two@x\n"}, active="1"), "1"),
], ids=["move", "swap"])
def test_with_no_switch_logged_a_renumbering_keeps_the_live_account_paying(env, line, roster, paid):
    backup, config, project = env
    base = time.time() - 1000
    _log_lines(backup, (base + 500, line))
    _write(project / "s.jsonl", [_user(base + 100), _reply(base + 101, "m1"),
                                 _user(base + 600), _reply(base + 601, "m2")])
    ledger = _ledger(backup, config, roster)
    assert [p.account for p in ledger.prompts(roster=roster)] == [paid, paid]


def test_a_switch_after_a_move_is_read_in_the_slot_numbers_of_its_day(env):
    backup, config, project = env
    base = time.time() - 1000
    _log_lines(backup, (base + 100, "Switched from account 2 to 1"),
               (base + 200, "Moved slot: 1 (a@example.com) -> 4"),
               (base + 500, "Switched from account 4 to 2"))
    _write(project / "s.jsonl", [_user(base + 300), _reply(base + 301, "m1"),
                                 _user(base + 600), _reply(base + 601, "m2")])
    roster = tokens.Roster({"4": "a@example.com\norg-1", "2": "b@example.com\norg-1"}, active="2")
    ledger = _ledger(backup, config, roster)
    assert [p.account for p in ledger.prompts(roster=roster)] == ["4", "2"]


def test_a_request_before_a_switch_keeps_its_account_through_a_later_swap(env):
    backup, config, project = env
    base = time.time() - 1000
    _log_lines(backup, (base + 500, "Switched from account 1 to 2"),
               (base + 800, "Swapped slots: 1 (a@example.com) <-> 2 (b@example.com)"))
    _write(project / "s.jsonl", [_user(base + 100), _reply(base + 101, "m1"),
                                 _user(base + 700), _reply(base + 701, "m2")])
    roster = tokens.Roster({"2": "a@example.com\norg-1", "1": "b@example.com\norg-1"}, active="1")
    ledger = _ledger(backup, config, roster)
    assert [p.account for p in ledger.prompts(roster=roster)] == ["2", "1"]


def test_missing_projects_dir_is_harmless(tmp_path):
    ledger = tokens.Ledger(tmp_path, config_dir=tmp_path / "nothing")
    ledger.refresh(ROSTER, force=True)
    assert ledger.prompts() == []
    assert not (tmp_path / "cache").exists()  # no cache file and no lock file


# -- Edge cases raised in review of #612 (zyuzka) ----------------------------
#
# A switch can land while a request is in flight, while a prompt is being
# answered, while two sessions run side by side, or while a subagent works.
# Each request must go to the account it was *sent* on. And one response can
# appear in more than one record or file, and must be counted once.


def test_request_in_flight_during_a_switch_stays_with_the_account_that_sent_it(env):
    # Sent on account 1 at +100, switch to 2 at +105, reply written at +110.
    # The reply's own timestamp is after the switch, but the request left
    # (and was paid for) before it.
    backup, config, project = env
    base = time.time() - 1000
    _log_switches(backup, (base + 105, "1", "2"))
    _write(project / "s.jsonl", [_user(base + 100), _reply(base + 110, "m1", inp=40)])
    ledger = _ledger(backup, config)
    assert ledger.totals(0) == {
        "1": {"sent": 40, "received": 5, "calls": 1, "prompts": 1, "cache_read": 0,
              "uncertain_calls": 0, "uncertain_sent": 0}
    }
    assert ledger.prompts()[0].accounts == {"1": {"calls": 1, "sent": 40, "received": 5}}


def test_a_switch_mid_prompt_splits_that_prompt_between_accounts(env):
    # One prompt, two requests: the first on account 1, then a switch while a
    # tool ran, then the second on account 2. Crediting the whole prompt to
    # whoever was active when it was typed would bill account 1 for both.
    backup, config, project = env
    base = time.time() - 1000
    _log_switches(backup, (base + 150, "1", "2"))
    _write(project / "s.jsonl", [
        _user(base + 100),
        _reply(base + 101, "m1", inp=10, out=1),   # sent +100 -> account 1
        _tool_result(base + 200),                  # tool finished after the switch
        _reply(base + 201, "m2", inp=20, out=2),   # sent +200 -> account 2
    ])
    ledger = _ledger(backup, config)

    [prompt] = ledger.prompts()
    assert prompt.account == "1"  # who served the first request
    assert prompt.split
    assert prompt.accounts == {
        "1": {"calls": 1, "sent": 10, "received": 1},
        "2": {"calls": 1, "sent": 20, "received": 2},
    }

    totals = ledger.totals(0)
    assert (totals["1"]["sent"], totals["2"]["sent"]) == (10, 20)
    # A split prompt counts once under each account that served it.
    assert totals["1"]["prompts"] == totals["2"]["prompts"] == 1


def test_requests_just_after_a_switch_are_reported_as_uncertain(env):
    # Crediting by send time assumes Claude Code used the new login from its
    # first request after the switch. Nothing in the transcript proves it, so
    # requests sent within UNCERTAIN_AFTER_SWITCH_S of a switch are counted
    # separately, to show how much of the report rests on that assumption.
    backup, config, project = env
    base = time.time() - 1000
    window = tokens.UNCERTAIN_AFTER_SWITCH_S
    _log_switches(backup, (base + 100, "1", "2"))
    _write(project / "s.jsonl", [
        _user(base + 50), _reply(base + 51, "m1", inp=1),                  # before: sure
        _tool_result(base + 110), _reply(base + 111, "m2", inp=2),         # 10 s after: unsure
        _tool_result(base + 100 + window + 5), _reply(base + 100 + window + 6, "m3", inp=4),
    ])
    totals = _ledger(backup, config).totals(0)
    assert (totals["1"]["uncertain_calls"], totals["1"]["uncertain_sent"]) == (0, 0)
    assert (totals["2"]["uncertain_calls"], totals["2"]["uncertain_sent"]) == (1, 2)
    assert totals["2"]["calls"] == 2  # still credited to the new account


def test_overlapping_sessions_are_each_credited_by_time(env):
    # Two terminals, one login. Session A runs across the switch, session B
    # starts after it. Each request goes to the account of its own send time.
    backup, config, project = env
    base = time.time() - 1000
    _log_switches(backup, (base + 300, "1", "2"))
    _write(project / "a.jsonl", [
        _user(base + 100), _reply(base + 101, "a1", inp=1),
        _tool_result(base + 350), _reply(base + 351, "a2", inp=2),
    ])
    _write(project / "b.jsonl", [
        _user(base + 200), _reply(base + 201, "b1", inp=4),
        _tool_result(base + 400), _reply(base + 401, "b2", inp=8),
    ])
    totals = _ledger(backup, config).totals(0)
    assert totals["1"]["sent"] == 1 + 4   # a1, b1: both sent before +300
    assert totals["2"]["sent"] == 2 + 8   # a2, b2: both sent after
    assert totals["1"]["prompts"] == totals["2"]["prompts"] == 2


def test_subagent_requests_after_a_switch_go_to_the_new_account(env):
    # The parent prompt was typed on account 1. Its subagent kept working
    # after the switch to 2, and those requests were paid by 2.
    backup, config, project = env
    base = time.time() - 1000
    _log_switches(backup, (base + 150, "1", "2"))
    _write(project / "sess1.jsonl", [_user(base + 100), _reply(base + 101, "m1", inp=10)])
    sub = project / "sess1" / "subagents"
    sub.mkdir(parents=True)
    _write(sub / "agent-a.jsonl", [
        _user(base + 102, "parent's instructions"), _reply(base + 103, "s1", inp=20),
        _tool_result(base + 200), _reply(base + 201, "s2", inp=40),
    ])
    [prompt] = _ledger(backup, config).prompts()
    assert prompt.key == "sess1:1"  # joined the parent prompt, not "sess1:0"
    assert {slot: share["sent"] for slot, share in prompt.accounts.items()} == {
        "1": 10 + 20, "2": 40,
    }


def test_newest_sessions_are_read_first_and_main_transcripts_before_their_subagents(env):
    # A subagent request finds its prompt in the parent's file, so the parent
    # is read first; the newest session comes first, so a bounded read
    # completes the recent windows before the old ones.
    backup, config, project = env
    now = time.time()
    _write(project / "old.jsonl", [_user(now - 500), _reply(now - 499, "o1")])
    _write(project / "new.jsonl", [_user(now - 100), _reply(now - 99, "n1")])
    sub = project / "new" / "subagents"
    sub.mkdir(parents=True)
    _write(sub / "agent-a.jsonl", [_user(now - 98, isSidechain=True), _reply(now - 97, "s1")])
    os.utime(project / "old.jsonl", (now - 499, now - 499))
    os.utime(project / "new.jsonl", (now - 99, now - 99))
    os.utime(sub / "agent-a.jsonl", (now - 97, now - 97))
    ledger = tokens.Ledger(backup, config_dir=config)
    walked, _cut = ledger._walk(None)
    ordered = [item[0].name for item in ledger._scan_order(walked)]
    assert ordered == ["new.jsonl", "agent-a.jsonl", "old.jsonl"]


def test_a_response_copied_into_a_resumed_session_is_counted_once(env):
    # Resuming or forking a session starts a new file that repeats earlier
    # records, message ids included. Counting per file would double them.
    backup, config, project = env
    now = time.time()
    original = [_user(now - 100), _reply(now - 99, "m1", inp=100)]
    _write(project / "first.jsonl", original)
    _write(project / "resumed.jsonl", original + [_user(now - 50), _reply(now - 49, "m2", inp=7)])
    ledger = _ledger(backup, config)
    assert sum(p.calls for p in ledger.prompts()) == 2
    assert sum(row["sent"] for row in ledger.totals(0).values()) == 100 + 7


def test_a_response_copied_into_a_later_scan_is_still_counted_once(env):
    # Same as above, but the copy appears after the original was already
    # read. The message ids remembered in the cache must catch it.
    backup, config, project = env
    now = time.time()
    _write(project / "first.jsonl", [_user(now - 100), _reply(now - 99, "m1", inp=100)])
    _ledger(backup, config)
    _write(project / "resumed.jsonl", [_user(now - 100), _reply(now - 99, "m1", inp=100)])
    restarted = _ledger(backup, config)  # loads the cache, then reads the copy
    assert sum(p.calls for p in restarted.prompts()) == 1


def test_a_copy_keeps_the_earliest_send_time_whatever_the_read_order(env):
    # A copy that Claude Code re-stamped later must not move the request
    # across a switch, whichever file is read first.
    backup, config, project = env
    base = time.time() - 1000
    _log_switches(backup, (base + 150, "1", "2"))
    _write(project / "first.jsonl", [_user(base + 100), _reply(base + 101, "m1", out=5)])
    _write(project / "copy.jsonl", [_user(base + 200), _reply(base + 201, "m1", out=9)])
    for order in ((base + 101, base + 201), (base + 201, base + 101)):
        os.utime(project / "first.jsonl", (order[0], order[0]))
        os.utime(project / "copy.jsonl", (order[1], order[1]))
        for stale in (backup / "cache").glob("*"):
            stale.unlink()
        totals = _ledger(backup, config).totals(0)
        assert set(totals) == {"1"}
        assert (totals["1"]["calls"], totals["1"]["received"]) == (1, 9)


def test_a_block_after_a_tool_result_is_not_a_new_request(env):
    # With parallel tool calls Claude Code writes: block 1 (tool call), its
    # tool result, block 2 (tool call) - all from one response. Block 2
    # repeats the message id and must not count as a second request.
    backup, config, project = env
    now = time.time()
    _write(project / "s.jsonl", [
        _user(now - 10), _reply(now - 9, "m1"), _tool_result(now - 8), _reply(now - 7, "m1"),
    ])
    assert _ledger(backup, config).prompts()[0].calls == 1


def test_a_later_block_reporting_more_output_wins(env):
    backup, config, project = env
    now = time.time()
    _write(project / "s.jsonl", [_user(now - 10), _reply(now - 9, "m1", out=5),
                                 _reply(now - 8, "m1", out=9)])
    assert _ledger(backup, config).prompts()[0].received == 9


def test_a_long_gap_before_a_reply_falls_back_to_the_reply_time(env):
    # A trigger an hour before its reply is not a real request time (the
    # session was resumed, or the trigger record is missing). Use the reply
    # time, which puts this request after the switch.
    backup, config, project = env
    base = time.time() - 10_000
    _log_switches(backup, (base + 1800, "1", "2"))
    _write(project / "s.jsonl", [_user(base), _reply(base + 3600, "m1")])
    assert set(_ledger(backup, config).totals(0)) == {"2"}


def test_a_retried_request_is_sent_when_the_retry_goes_out(env):
    # The prompt was typed on account 1, the first attempt failed, and the
    # retry Claude Code announced went out after the switch: account 2 paid.
    backup, config, project = env
    base = time.time() - 1000
    _log_switches(backup, (base + 150, "1", "2"))
    _write(project / "s.jsonl", [
        _user(base + 100), _retry(base + 120, 60_000), _reply(base + 185, "m1"),
    ])
    assert set(_ledger(backup, config).totals(0)) == {"2"}


@pytest.mark.parametrize("delay", [10**400, -5, 2 * 3600 * 1000])
def test_a_retry_announced_out_of_reach_moves_no_send_time(env, delay):
    backup, config, project = env
    base = time.time() - 1000
    _write(project / "s.jsonl", [_user(base + 100), _retry(base + 120, delay), _reply(base + 185, "m1")])
    [request] = _ledger(backup, config)._requests
    assert request.sent_ts == pytest.approx(base + 100, abs=0.01)  # the prompt stays the trigger


def test_hours_filter_uses_the_send_time(env):
    # Sent before the cut-off, written after it: outside the window, like
    # the list's figures (one notion of time).
    backup, config, project = env
    base = time.time() - 1000
    _write(project / "s.jsonl", [_user(base + 90), _reply(base + 110, "m1")])
    ledger = _ledger(backup, config)
    assert ledger.totals(base + 100) == {}
    assert ledger.prompts(base + 100) == []
    assert set(ledger.totals(base + 80)) == {"1"}


def test_switches_in_rotated_logs_are_read(env):
    # The log rotates at 1 MB. A switch only in claude-swap.log.1 must still
    # count, or older requests land on the wrong account.
    backup, config, project = env
    base = time.time() - 1000
    _log_switches(backup, (base + 100, "1", "2"), name="claude-swap.log.1")
    _log_switches(backup, (base + 500, "2", "3"))
    _write(project / "s.jsonl", [
        _user(base + 50), _reply(base + 51, "m1"),
        _user(base + 200), _reply(base + 201, "m2"),
        _user(base + 600), _reply(base + 601, "m3"),
    ])
    assert [p.account for p in _ledger(backup, config).prompts()] == ["1", "2", "3"]


def test_switches_survive_log_rotation(env):
    # Once read, a switch stays in the ledger even after the log that held
    # it is gone.
    backup, config, project = env
    base = time.time() - 1000
    _log_switches(backup, (base + 100, "1", "2"))
    _write(project / "s.jsonl", [_user(base + 200), _reply(base + 201, "m1")])
    _ledger(backup, config)
    (backup / "claude-swap.log").unlink()
    _write(project / "s.jsonl", [_user(base + 300), _reply(base + 301, "m2")], mode="a")
    assert set(_ledger(backup, config).totals(0)) == {"2"}


def test_switch_times_keep_their_milliseconds(env):
    # Sent 0.3 s before a switch logged at ...,800 ms. Dropping the
    # milliseconds would move the switch earlier than the request.
    backup, config, project = env
    base = float(int(time.time()) - 1000)
    _log_switches(backup, (base + 0.8, "1", "2"))
    _write(project / "s.jsonl", [_user(base + 0.5), _reply(base + 2, "m1")])
    assert set(_ledger(backup, config).totals(0)) == {"1"}


def test_activations_and_a_switch_from_nowhere_count_as_switches(env):
    # A forced activation and a switch with no prior live account are logged
    # with other words than a plain switch.
    backup, config, project = env
    base = time.time() - 1000
    _log_lines(backup,
               (base + 100, "Switched from account None to 2"),
               (base + 300, "Activated account 3 (forced, backup of current login skipped)"),
               (base + 500, "Activated account 1 (no prior live account)"))
    _write(project / "s.jsonl", [
        _user(base + 50), _reply(base + 51, "m0"),
        _user(base + 200), _reply(base + 201, "m1"),
        _user(base + 400), _reply(base + 401, "m2"),
        _user(base + 600), _reply(base + 601, "m3"),
    ])
    assert [p.account for p in _ledger(backup, config).prompts()] == ["?", "2", "3", "1"]


def test_a_line_read_again_under_another_time_zone_is_the_same_event(env, monkeypatch):
    backup, config, project = env
    base = time.time() - 1000
    _log_switches(backup, (base + 100, "1", "2"))
    _write(project / "s.jsonl", [_user(base + 200), _reply(base + 201, "m1")])
    ledger = _ledger(backup, config)
    assert len(ledger._events) == 1
    if sys.platform == "win32":
        return  # no tzset
    monkeypatch.setenv("TZ", "Pacific/Kiritimati")
    time.tzset()
    try:
        ledger.refresh(ROSTER, force=True)
        assert len(ledger._events) == 1
        assert set(ledger.totals(0)) == {"2"}
    finally:
        monkeypatch.delenv("TZ")
        time.tzset()


# -- Identity: history follows the account through renumbering ---------------


def test_history_follows_an_account_through_a_swap(env):
    # Slot 2 was active when the request was sent; the two slots were then
    # swapped, so that account is slot 1 today.
    backup, config, project = env
    base = time.time() - 1000
    _log_lines(backup, (base + 100, "Switched from account 1 to 2"),
               (base + 500, "Swapped slots: 1 (a@x) <-> 2 (b@x)"))
    _write(project / "s.jsonl", [_user(base + 200), _reply(base + 201, "m1"),
                                 _user(base + 600), _reply(base + 601, "m2")])
    assert [p.account for p in _ledger(backup, config).prompts()] == ["1", "1"]


def test_history_follows_an_account_through_a_move(env):
    backup, config, project = env
    base = time.time() - 1000
    _log_lines(backup, (base + 100, "Switched from account 1 to 2"),
               (base + 500, "Moved slot: 2 (a@x) -> 5"))
    _write(project / "s.jsonl", [_user(base + 200), _reply(base + 201, "m1")])
    roster = tokens.Roster({"1": "one@x\n", "5": "five@x\n"}, active="5")
    assert [p.account for p in _ledger(backup, config, roster).prompts(roster=roster)] == ["5"]


def test_a_removed_account_resolves_through_the_line_that_re_added_it(env):
    backup, config, project = env
    base = time.time() - 1000
    _log_lines(backup, (base + 100, "Switched from account 1 to 2"),
               (base + 500, "Removed account 2: two@x"),
               (base + 600, "Added account 2: two@x (org: personal)"))
    _write(project / "s.jsonl", [_user(base + 200), _reply(base + 201, "m1")])
    assert [p.account for p in _ledger(backup, config).prompts()] == ["2"]


def test_a_removed_account_never_resolves_to_a_live_one_by_email_alone(env):
    # The slot was re-used by another account: the old one's tokens stay
    # under a tag of their own ("?" in the slot views).
    backup, config, project = env
    base = time.time() - 1000
    _log_lines(backup, (base + 100, "Switched from account 1 to 2"),
               (base + 500, "Removed account 2: old@x"),
               (base + 600, "Added account 2 from file: two@x"))
    _write(project / "s.jsonl", [_user(base + 200), _reply(base + 201, "m1")])
    assert [p.account for p in _ledger(backup, config).prompts()] == ["?"]


# A plain add stores the login Claude Code is using and makes it the active
# account; cswap logs only the add line, no switch.
_PLAIN_ADD = (
    "Switched from account 1 to 2",
    "Added account 3: three@x (org: personal)",
    "Switched from account 3 to 1",
)


def _three_prompts(project, base):
    _write(project / "s.jsonl", [_user(base + 200), _reply(base + 201, "m1"),
                                 _user(base + 400), _reply(base + 401, "m2"),
                                 _user(base + 600), _reply(base + 601, "m3")])


def test_a_plain_add_makes_the_added_account_the_one_that_pays(env):
    backup, config, project = env
    base = time.time() - 1000
    _log_lines(backup, *zip((base + 100, base + 300, base + 500), _PLAIN_ADD))
    _three_prompts(project, base)
    assert [p.account for p in _ledger(backup, config).prompts()] == ["2", "3", "1"]


@pytest.mark.parametrize("org", [" (org: personal)", ""])
def test_a_plain_add_counts_also_where_an_older_ledger_stored_it_as_a_renumbering(env, org):
    # Without the organization (lines logged before cswap wrote it) the
    # identity comes from the slot, so the stored event must not be replayed.
    backup, config, project = env
    base = time.time() - 1000
    lines = (_PLAIN_ADD[0], _PLAIN_ADD[1].replace(" (org: personal)", org), _PLAIN_ADD[2])
    _log_lines(backup, *zip((base + 100, base + 300, base + 500), lines))
    _three_prompts(project, base)
    _ledger(backup, config)
    cache = backup / "cache" / tokens.CACHE_FILENAME
    raw = json.loads(cache.read_text(encoding="utf-8"))
    raw["events"] = [[e[0], "add", *e[2:]] if e[1] == "addlive" else e for e in raw["events"]]
    cache.write_text(json.dumps(raw), encoding="utf-8")
    ledger = tokens.Ledger(backup, config_dir=config)
    ledger.refresh(ROSTER, force=True)
    assert sorted(e.kind for e in ledger._events) == ["add", "addlive", "switch", "switch"]
    assert [p.account for p in ledger.prompts()] == ["2", "3", "1"]


def test_requests_before_the_first_account_line_go_to_the_account_a_plain_add_saved(env):
    # Claude Code was signed in to that account when cswap added it, which is
    # a better guess for the time before than today's live slot.
    backup, config, project = env
    base = time.time() - 1000
    _log_lines(backup, (base + 300, "Added account 2: two@x (org: personal)"))
    _write(project / "s.jsonl", [_user(base + 200), _reply(base + 201, "m1"),
                                 _user(base + 400), _reply(base + 401, "m2")])
    assert [p.account for p in _ledger(backup, config).prompts()] == ["2", "2"]


def test_a_plain_update_makes_that_slot_the_one_that_pays(env):
    # The slot is still resolved after a later removal and a re-add by
    # sign-in, which itself changes no account.
    backup, config, project = env
    base = time.time() - 1000
    _log_lines(backup, (base + 100, "Switched from account 1 to 2"),
               (base + 300, "Updated credentials for account 3: three@x"),
               (base + 500, "Removed account 3: three@x"),
               (base + 550, "Added account 3 by sign-in: three@x (org: personal)"))
    _three_prompts(project, base)
    assert [p.account for p in _ledger(backup, config).prompts()] == ["2", "3", "3"]


def test_sign_in_lines_and_an_add_from_a_token_change_no_account(env):
    backup, config, project = env
    base = time.time() - 1000
    _log_lines(backup, (base + 100, "Switched from account 1 to 2"),
               (base + 300, "Updated credentials for account 3 by sign-in: three@x"),
               (base + 350, "Added account 5 by sign-in: five@x (org: personal)"),
               (base + 500, "Added account 4 from token: four@x"))
    _three_prompts(project, base)
    roster = tokens.Roster({**ROSTER.slots, "4": "four@x\n", "5": "five@x\n"}, active="2")
    ledger = _ledger(backup, config, roster)
    assert [p.account for p in ledger.prompts(roster=roster)] == ["2", "2", "2"]


def test_a_plain_update_is_resolved_through_later_renumbering(env):
    # The only account line: slot 3 was live before it too, and that account
    # is slot 1 today.
    backup, config, project = env
    base = time.time() - 1000
    _log_lines(backup, (base + 300, "Updated credentials for account 3: one@x"),
               (base + 500, "Swapped slots: 3 (one@x) <-> 1 (three@x)"))
    _write(project / "s.jsonl", [_user(base + 200), _reply(base + 201, "m1"),
                                 _user(base + 400), _reply(base + 401, "m2")])
    assert [p.account for p in _ledger(backup, config).prompts()] == ["1", "1"]


def test_a_plain_add_or_update_opens_no_uncertain_band(env):
    # Claude Code already used the login cswap recorded, so the requests right
    # after the line do not rest on it picking up a switch.
    backup, config, project = env
    base = time.time() - 1000
    _log_lines(backup, (base + 100, "Added account 2: two@x (org: personal)"),
               (base + 300, "Updated credentials for account 3: three@x"))
    _write(project / "s.jsonl", [_user(base + 110), _reply(base + 111, "m1"),
                                 _user(base + 310), _reply(base + 311, "m2")])
    totals = _ledger(backup, config).totals(0)
    assert [(totals[slot]["calls"], totals[slot]["uncertain_calls"]) for slot in ("2", "3")] == [
        (1, 0), (1, 0),
    ]


def test_identity_tag_matches_the_plan_store_key():
    assert tokens.identity_tag("a@x", "org-1") == tokens.tag_for_key(
        subscription.identity_key("a@x", "org-1")
    )
    assert tokens.identity_tag("a@x", None) == tokens.tag_for_key(
        subscription.identity_key("a@x", "")
    )


# -- Reading within a time budget --------------------------------------------


def _ticking_monotonic(monkeypatch, step=1.0):
    """``time.monotonic`` that advances ``step`` on every call."""
    counter = itertools.count()
    monkeypatch.setattr(tokens.time, "monotonic", lambda: next(counter) * step)


def test_a_deadline_stops_the_read_and_the_next_refresh_resumes_it(env, monkeypatch):
    backup, config, project = env
    now = time.time()
    _write(project / "s.jsonl", [_user(now - 100 + i, f"p{i}") if i % 2 == 0 else _reply(now - 100 + i, f"m{i}")
                                 for i in range(40)])
    monkeypatch.setattr(tokens, "READ_CHUNK", 400)
    monkeypatch.setattr(tokens, "MIN_SCAN_S", 0.0)
    monkeypatch.setattr(tokens, "SAVE_RESERVE_S", 0.0)
    monkeypatch.setattr(tokens, "SAVE_RESERVE_PER_REQUEST_S", 0.0)
    _ticking_monotonic(monkeypatch)
    ledger = tokens.Ledger(backup, config_dir=config)
    ledger.refresh(ROSTER, deadline=tokens.time.monotonic() + 5, force=True)
    cut = ledger.coverage()
    assert not cut.complete and cut.pending_bytes > 0
    read_so_far = sum(p.calls for p in ledger.prompts())
    assert 0 < read_so_far < 20
    assert not cut.covers(now - 100)
    [info] = ledger._files.values()
    assert info["off"] > 0
    ledger.refresh(ROSTER, force=True)
    assert ledger.coverage().complete
    assert sum(p.calls for p in ledger.prompts()) == 20
    one_shot = tokens.Ledger(backup / "other", config_dir=config)
    one_shot.refresh(ROSTER, force=True)
    assert ledger.totals(0) == one_shot.totals(0)


def test_a_line_longer_than_a_piece_is_read_whole(env, monkeypatch):
    backup, config, project = env
    now = time.time()
    monkeypatch.setattr(tokens, "READ_CHUNK", 64)
    _write(project / "s.jsonl", [_user(now - 10, "x" * 500), _reply(now - 9, "m1", inp=42)])
    assert _ledger(backup, config).prompts()[0].sent == 42


def test_a_cancelled_refresh_saves_nothing(env):
    backup, config, project = env
    now = time.time()
    _write(project / "s.jsonl", [_user(now - 10), _reply(now - 9, "m1")])
    cancel = threading.Event()
    cancel.set()
    ledger = tokens.Ledger(backup, config_dir=config)
    ledger.refresh(ROSTER, cancel=cancel, force=True)
    assert not (backup / "cache" / tokens.CACHE_FILENAME).exists()


def test_the_refresh_thread_finishes_and_can_be_waited_for(env):
    backup, config, project = env
    now = time.time()
    _write(project / "s.jsonl", [_user(now - 10), _reply(now - 9, "m1")])
    ledger = tokens.Ledger(backup, config_dir=config)
    refresh = tokens.start_refresh(ledger, ROSTER, None, force=True)
    assert refresh.wait(10.0)
    assert ledger.prompts()[0].calls == 1


def test_a_second_scan_within_the_throttle_reads_nothing_new(env):
    backup, config, project = env
    now = time.time()
    _write(project / "s.jsonl", [_user(now - 10), _reply(now - 9, "m1")])
    _ledger(backup, config)
    _write(project / "s.jsonl", [_tool_result(now - 5), _reply(now - 4, "m2")], mode="a")
    again = tokens.Ledger(backup, config_dir=config)  # another process
    again.refresh(ROSTER)
    assert again.prompts()[0].calls == 1
    again.refresh(ROSTER, force=True)
    assert again.prompts()[0].calls == 2


def test_the_throttle_does_not_apply_while_files_are_unread(env, monkeypatch):
    backup, config, project = env
    now = time.time()
    _write(project / "s.jsonl", [_user(now - 100 + i, f"p{i}") if i % 2 == 0 else _reply(now - 100 + i, f"m{i}")
                                 for i in range(40)])
    monkeypatch.setattr(tokens, "READ_CHUNK", 400)
    monkeypatch.setattr(tokens, "MIN_SCAN_S", 0.0)
    monkeypatch.setattr(tokens, "SAVE_RESERVE_S", 0.0)
    monkeypatch.setattr(tokens, "SAVE_RESERVE_PER_REQUEST_S", 0.0)
    _ticking_monotonic(monkeypatch)
    ledger = tokens.Ledger(backup, config_dir=config)
    ledger.refresh(ROSTER, deadline=tokens.time.monotonic() + 5, force=True)
    assert not ledger.coverage().complete
    ledger.refresh(ROSTER)  # inside REFRESH_MIN_S, but files are pending
    assert ledger.coverage().complete


def test_a_scan_held_by_another_process_is_skipped(env):
    backup, config, project = env
    now = time.time()
    _write(project / "s.jsonl", [_user(now - 10), _reply(now - 9, "m1")])
    ledger = tokens.Ledger(backup, config_dir=config)
    lock = FileLock(ledger.lock_path)
    assert lock.acquire(timeout=1)
    try:
        ledger.refresh(ROSTER, force=True)
        assert ledger.prompts() == []
    finally:
        lock.release()
    ledger.refresh(ROSTER, force=True)
    assert ledger.prompts()[0].calls == 1


def test_another_process_saves_are_taken_before_scanning(env):
    backup, config, project = env
    now = time.time()
    _write(project / "a.jsonl", [_user(now - 10), _reply(now - 9, "m1")])
    first = _ledger(backup, config)
    _write(project / "b.jsonl", [_user(now - 8), _reply(now - 7, "m2")])
    _ledger(backup, config)  # another process reads b and saves
    first.refresh(ROSTER, force=True)
    assert sum(p.calls for p in first.prompts()) == 2


def test_a_never_scanned_ledger_covers_nothing(env):
    backup, config, project = env
    ledger = tokens.Ledger(backup, config_dir=config)
    assert not ledger.coverage().covers(0)
    [count] = ledger.span_totals([tokens.Span("x", 0)], ROSTER)
    assert not count.complete


def test_a_save_between_the_reload_and_the_file_lock_is_kept(env, monkeypatch):
    # Another process saves after this one reloaded but before it takes the
    # lock, and Claude Code then deletes the transcript only that save read.
    backup, config, project = env
    now = time.time()
    _write(project / "a.jsonl", [_user(now - 10), _reply(now - 9, "m1", inp=1)])
    _write(project / "b.jsonl", [_user(now - 8), _reply(now - 7, "m2", inp=10)])
    first = tokens.Ledger(backup, config_dir=config)

    class SavedMeanwhile(FileLock):
        fired = False

        def acquire(self, timeout=None):
            if not SavedMeanwhile.fired:
                SavedMeanwhile.fired = True
                tokens.Ledger(backup, config_dir=config).refresh(ROSTER, force=True)
                (project / "b.jsonl").unlink()
            return super().acquire(timeout)

    monkeypatch.setattr(tokens, "FileLock", SavedMeanwhile)
    first.refresh(ROSTER, force=True)
    assert sum(p.sent for p in first.prompts()) == 11
    on_disk = tokens.Ledger(backup, config_dir=config)
    assert sum(p.sent for p in on_disk.prompts(roster=ROSTER)) == 11


def test_a_walk_cut_by_the_deadline_leaves_figures_from_before_the_scan_incomplete(env, monkeypatch):
    # The walk checks its deadline every 500 entries. New requests only in
    # files it never listed must not read as complete, and the throttle must
    # not hold back the read that finds them. 600 one-line files: about 0.2 MB.
    backup, config, project = env
    now = time.time()
    for i in range(600):
        _write(project / f"s{i:03d}.jsonl", [_reply(now - 100 + i * 0.01, f"m{i}", inp=1, out=0)])
    ledger = _ledger(backup, config)
    with os.scandir(project) as it:
        listed_last = [entry.name for entry in it][-50:]
    for name in listed_last:
        _write(project / name, [_reply(now - 1, f"new-{name}", inp=1000, out=0)], mode="a")
    monkeypatch.setattr(tokens, "MIN_SCAN_S", 0.0)
    monkeypatch.setattr(tokens, "SAVE_RESERVE_S", 0.0)
    monkeypatch.setattr(tokens, "SAVE_RESERVE_PER_REQUEST_S", 0.0)
    _ticking_monotonic(monkeypatch)
    span = tokens.Span(ROSTER.tags()["1"], now - 200)
    ledger.refresh(ROSTER, deadline=tokens.time.monotonic(), force=True)
    assert not ledger.coverage().complete
    assert [(c.sent, c.complete) for c in ledger.span_totals([span], ROSTER)] == [(600, False)]
    ledger.refresh(ROSTER)  # inside REFRESH_MIN_S, not forced
    assert ledger.coverage().complete
    assert [(c.sent, c.complete) for c in ledger.span_totals([span], ROSTER)] == [(50_600, True)]


# -- Older history -----------------------------------------------------------


def _clock(ts):
    return lambda: ts


def test_old_requests_are_folded_into_hourly_sums_and_the_period_sum_is_unchanged(env, monkeypatch):
    monkeypatch.setattr(tokens, "RETENTION_S", 8 * DAY)
    backup, config, project = env
    now = time.time()
    old, recent = now - 20 * DAY, now - 2 * DAY
    _write(project / "s.jsonl", [_user(old), _reply(old + 1, "m1", inp=100, out=3),
                                 _user(recent), _reply(recent + 1, "m2", inp=7, out=1)])
    tag = ROSTER.tags()["1"]
    span = tokens.Span(tag, now - 30 * DAY)
    ledger = _ledger(backup, config, clock=_clock(now))
    [before] = ledger.span_totals([span], ROSTER)
    assert (before.sent, before.received, before.complete) == (107, 4, True)
    assert len(ledger._requests) == 1 and ledger._hours[tag]
    assert ledger.totals(0)["1"]["calls"] == 1  # the per-prompt views keep 8 days
    [after] = tokens.Ledger(backup, config_dir=config).span_totals([span], ROSTER)
    assert (after.sent, after.received) == (107, 4)


def test_the_fold_waits_for_a_complete_scan(env, monkeypatch):
    monkeypatch.setattr(tokens, "RETENTION_S", 8 * DAY)
    backup, config, project = env
    now = time.time()
    old = now - 20 * DAY
    _write(project / "s.jsonl", [_user(old + i, f"p{i}") if i % 2 == 0 else _reply(old + i, f"m{i}")
                                 for i in range(40)])
    monkeypatch.setattr(tokens, "READ_CHUNK", 400)
    monkeypatch.setattr(tokens, "MIN_SCAN_S", 0.0)
    monkeypatch.setattr(tokens, "SAVE_RESERVE_S", 0.0)
    monkeypatch.setattr(tokens, "SAVE_RESERVE_PER_REQUEST_S", 0.0)
    _ticking_monotonic(monkeypatch)
    ledger = tokens.Ledger(backup, config_dir=config, clock=_clock(now))
    ledger.refresh(ROSTER, deadline=tokens.time.monotonic() + 5, force=True)
    assert not ledger.coverage().complete
    assert ledger._hours == {} and ledger._requests
    ledger.refresh(ROSTER, force=True)
    assert ledger.coverage().complete and not ledger._requests


def test_a_copy_older_than_the_fold_line_is_not_counted_again(env, monkeypatch):
    monkeypatch.setattr(tokens, "RETENTION_S", 8 * DAY)
    backup, config, project = env
    now = time.time()
    old = now - 20 * DAY
    _write(project / "first.jsonl", [_user(old), _reply(old + 1, "m1", inp=100)])
    _ledger(backup, config, clock=_clock(now))
    _write(project / "resumed.jsonl", [_user(old), _reply(old + 1, "m1", inp=100)])
    ledger = _ledger(backup, config, clock=_clock(now))
    [count] = ledger.span_totals([tokens.Span(ROSTER.tags()["1"], now - 30 * DAY)], ROSTER)
    assert count.sent == 100


def test_hours_older_than_the_history_floor_are_dropped(env):
    backup, config, project = env
    now = time.time()
    ancient = now - (tokens.HISTORY_DAYS + 2) * DAY
    _write(project / "s.jsonl", [_user(ancient), _reply(ancient + 1, "m1", inp=100),
                                 _user(now - 10), _reply(now - 9, "m2", inp=1)])
    ledger = _ledger(backup, config, clock=_clock(now))
    assert ledger._hours == {}
    [count] = ledger.span_totals([tokens.Span(ROSTER.tags()["1"], 0)], ROSTER)
    assert (count.sent, count.complete) == (1, False)  # before the history floor


def test_resumed_pieces_equal_one_pass_with_the_fold(env, monkeypatch):
    monkeypatch.setattr(tokens, "RETENTION_S", 8 * DAY)
    backup, config, project = env
    now = time.time()
    records = []
    for i in range(30):
        at = now - 20 * DAY + i * 3600 * 20
        records += [_user(at, f"p{i}"), _reply(at + 1, f"m{i}", inp=i + 1, out=1)]
    _write(project / "s.jsonl", records)
    one_shot = _ledger(backup / "one", config, clock=_clock(now))
    monkeypatch.setattr(tokens, "READ_CHUNK", 400)
    monkeypatch.setattr(tokens, "MIN_SCAN_S", 0.0)
    monkeypatch.setattr(tokens, "SAVE_RESERVE_S", 0.0)
    monkeypatch.setattr(tokens, "SAVE_RESERVE_PER_REQUEST_S", 0.0)
    _ticking_monotonic(monkeypatch)
    pieces = tokens.Ledger(backup / "pieces", config_dir=config, clock=_clock(now))
    for _ in range(100):
        pieces.refresh(ROSTER, deadline=tokens.time.monotonic() + 6, force=True)
        if pieces.coverage().complete:
            break
    assert pieces.coverage().complete
    span = tokens.Span(ROSTER.tags()["1"], now - 30 * DAY)
    assert pieces.span_totals([span], ROSTER) == one_shot.span_totals([span], ROSTER)
    assert pieces._hours == one_shot._hours
    assert pieces.totals(0) == one_shot.totals(0)


def test_history_starts_where_claude_code_stops_deleting_sessions(env):
    # Claude Code deletes sessions older than cleanupPeriodDays, so a first
    # scan can account for nothing older than that.
    backup, config, project = env
    now = time.time()
    (config / "settings.json").write_text(json.dumps({"cleanupPeriodDays": 10}))
    _write(project / "s.jsonl", [_user(now - 10), _reply(now - 9, "m1")])
    ledger = _ledger(backup, config, clock=_clock(now))
    assert ledger.coverage().history_from == tokens._floor_hour(now - 10 * DAY)
    assert not ledger.coverage().covers(now - 11 * DAY)
    assert ledger.coverage().covers(now - 9 * DAY)



def test_a_cleanup_period_past_any_number_reads_as_unset(env):
    backup, config, project = env
    now = time.time()
    (config / "settings.json").write_text('{"cleanupPeriodDays": 1e400}')
    _write(project / "s.jsonl", [_user(now - 10), _reply(now - 9, "m1")])
    ledger = _ledger(backup, config, clock=_clock(now))
    assert ledger.coverage().history_from == tokens._floor_hour(now - 30 * DAY)


def test_history_reaches_the_floor_when_claude_code_keeps_sessions_longer(env):
    backup, config, project = env
    now = time.time()
    days = tokens.HISTORY_DAYS + 10
    (config / "settings.json").write_text(json.dumps({"cleanupPeriodDays": days}))
    _write(project / "s.jsonl", [_user(now - 10), _reply(now - 9, "m1")])
    ledger = _ledger(backup, config, clock=_clock(now))
    assert ledger.coverage().history_from == tokens._floor_hour(now - tokens.HISTORY_S)


def test_a_cold_build_reads_back_only_as_far_as_claude_code_keeps_sessions(env):
    # The hourly sums reach back further than Claude Code keeps sessions, so
    # a first scan neither opens older files nor counts older requests.
    backup, config, project = env
    now = time.time()
    stale = now - 35 * DAY
    _write(project / "stale.jsonl", [_user(stale), _reply(stale + 1, "m1", inp=100)])
    os.utime(project / "stale.jsonl", (stale + 1, stale + 1))
    long_ago = now - 31 * DAY
    _write(project / "long.jsonl", [_user(long_ago), _reply(long_ago + 1, "m2", inp=10),
                                    _user(now - 10), _reply(now - 9, "m3", inp=1)])
    ledger = _ledger(backup, config, clock=_clock(now))
    assert ledger._hours == {}
    [count] = ledger.span_totals([tokens.Span(ROSTER.tags()["1"], 0)], ROSTER)
    assert count.sent == 1


def test_a_scan_weeks_later_keeps_the_hourly_sums_and_the_history_start(env):
    # Claude Code deletes the transcripts behind an hourly sum, so a later
    # complete scan keeps the sum and the history start as they were.
    backup, config, project = env
    # The pause stays inside Claude Code's cleanup period.
    (config / "settings.json").write_text(json.dumps({"cleanupPeriodDays": 60}))
    now = time.time()
    old = now - 25 * DAY
    _write(project / "s.jsonl", [_user(old), _reply(old + 1, "m1", inp=100, out=3)])
    history_from = _ledger(backup, config, clock=_clock(now)).coverage().history_from
    later = _ledger(backup, config, clock=_clock(now + 40 * DAY))
    assert later.coverage().complete
    assert later.coverage().history_from == history_from
    [count] = later.span_totals([tokens.Span(ROSTER.tags()["1"], history_from)], ROSTER)
    assert (count.sent, count.received, count.complete) == (100, 3, True)


@pytest.mark.parametrize("pause_days, moved", [(31, True), (29, False)])
def test_a_pause_longer_than_claude_codes_cleanup_moves_the_history_start(env, pause_days, moved):
    # Claude Code may delete a transcript written during a longer pause
    # before any scan reads it, so the figures from before its line are
    # lower bounds.
    backup, config, project = env
    now = time.time()
    _write(project / "s.jsonl", [_user(now - 10), _reply(now - 9, "m1")])
    first = _ledger(backup, config, clock=_clock(now)).coverage().history_from
    later = now + pause_days * DAY
    coverage = _ledger(backup, config, clock=_clock(later)).coverage()
    if moved:
        assert coverage.history_from == tokens._floor_hour(later - 30 * DAY)
        assert not coverage.covers(now)
    else:
        assert coverage.history_from == first
        assert coverage.covers(now)


def test_the_hourly_sums_are_kept_for_a_year_of_billing_periods():
    assert tokens.HISTORY_DAYS >= 400


def test_span_totals_by_window_and_model(env):
    backup, config, project = env
    base = time.time() - 1000
    _log_switches(backup, (base + 150, "1", "2"))
    _write(project / "s.jsonl", [
        _user(base + 100), _reply(base + 101, "m1", inp=10, out=1, model="claude-opus-5-5"),
        _tool_result(base + 200), _reply(base + 201, "m2", inp=20, out=2, model="claude-fable-5-1"),
        _tool_result(base + 300), _reply(base + 301, "m3", inp=40, out=4, model="claude-opus-5-5"),
    ])
    ledger = _ledger(backup, config)
    tags = ROSTER.tags()
    counts = ledger.span_totals([
        tokens.Span(tags["1"], base),
        tokens.Span(tags["2"], base),
        tokens.Span(tags["2"], base + 250),
        tokens.Span(tags["2"], base, "fable"),
        tokens.Span(tags["3"], base),
    ], ROSTER)
    assert [(c.sent, c.received, c.complete) for c in counts] == [
        (10, 1, True), (60, 6, True), (40, 4, True), (20, 2, True), (0, 0, True),
    ]


@pytest.mark.parametrize("damage", [
    {"files": ["oops"]},
    {"prompts": {"p": None}},
    {"prompts": {"p": ["x", "s", "proj"], "q": [1.0, "s", "proj"]}},
    {"requests": [["x"] * 10]},
    {"events": [["2026-12-01 10:00:00,000", "switch", None, "1", None, "x"],
                ["2026-12-01 10:00:01,000", "switch", None, "1", None, 1.0]]},
    {"events": [["2026-12-01 10:00:00,000", ["switch"], None, "1", None, 1.0]]},
    {"requests": [[1.0, -1e300, "s", None, "m", "x", 1, 0, 0, 1]]},
    {"events": [["2026-12-01 10:00:00,000", "switch", None, "1", None, float("nan")]]},
    {"prompts": {"p": [float("inf"), "s", "proj"]}},
    {"files": {"k": {"off": 0, "prev": float("nan")}}},
    {"hours": {"t": {"2026-13-01T00": [1, 1]}}},
    {"hours": {"t": {"2026-12-01T00": [10**400, 1]}}},
    {"hours": {"t": None}},
    {"scannedAt": "x"},
    {"ingestFrom": "x"},
    {"historyFrom": "x"},
    {"pendingBytes": "x"},
], ids=["files", "prompt-none", "prompt-time", "request", "event-time", "event-kind",
        "request-time-range", "event-time-nan", "prompt-time-inf", "file-prev-nan", "hours-key",
        "hours-count-huge", "hours", "scanned-at", "ingest-from", "history-from", "pending-bytes"])
def test_a_damaged_cache_entry_is_dropped_and_the_ledger_reads_on(env, damage, caplog):
    backup, config, project = env
    now = time.time()
    _write(project / "s.jsonl", [_user(now - 10), _reply(now - 9, "m1", inp=42)])
    cache = backup / "cache" / tokens.CACHE_FILENAME
    cache.parent.mkdir()
    base = {"version": tokens.CACHE_VERSION, "files": {}, "requests": [], "prompts": {},
            "events": [], "hours": {}}
    cache.write_text(json.dumps({**base, **damage}), encoding="utf-8")
    ledger = tokens.Ledger(backup, config_dir=config)
    ledger.refresh(ROSTER)  # not forced, as a list runs it
    assert [p.sent for p in ledger.prompts()] == [42]
    [count] = ledger.span_totals([tokens.Span(ROSTER.tags()["1"], now - 3600)], ROSTER)
    assert count.sent == 42
    assert "refresh failed" not in caplog.text


def test_a_damaged_read_state_is_dropped_and_the_file_read_again_without_counting_twice(env, caplog):
    backup, config, project = env
    now = time.time()
    _write(project / "s.jsonl", [_user(now - 10), _reply(now - 9, "m1", inp=42)])
    _ledger(backup, config)
    cache = backup / "cache" / tokens.CACHE_FILENAME
    raw = json.loads(cache.read_text(encoding="utf-8"))
    for info in raw["files"].values():
        info["off"] = "x"
    raw["scannedAt"] = None
    cache.write_text(json.dumps(raw), encoding="utf-8")
    ledger = tokens.Ledger(backup, config_dir=config)
    ledger.refresh(ROSTER)
    assert [p.sent for p in ledger.prompts()] == [42]
    assert "refresh failed" not in caplog.text


@pytest.mark.parametrize("lost", ["request", "cell"])
def test_a_dropped_request_or_hourly_sum_leaves_the_figures_before_it_incomplete(env, monkeypatch, lost):
    # Such a row exists nowhere else, so a figure that would have counted it
    # is a lower bound from then on.
    monkeypatch.setattr(tokens, "RETENTION_S", 8 * DAY)
    backup, config, project = env
    now = time.time()
    old = now - 20 * DAY
    _write(project / "s.jsonl", [_user(old), _reply(old + 1, "m1", inp=100),
                                 _user(now - 10), _reply(now - 9, "m2", inp=1)])
    ledger = _ledger(backup, config, clock=_clock(now))
    assert ledger.coverage().covers(now - 25 * DAY)
    cache = backup / "cache" / tokens.CACHE_FILENAME
    raw = json.loads(cache.read_text(encoding="utf-8"))
    if lost == "request":
        raw["requests"][0][7] = "x"
    else:
        [cells] = raw["hours"].values()
        cells[next(iter(cells))] = None
    cache.write_text(json.dumps(raw), encoding="utf-8")
    reloaded = tokens.Ledger(backup, config_dir=config, clock=_clock(now))
    assert reloaded.coverage().history_from == cache.stat().st_mtime
    assert not reloaded.coverage().covers(now - 25 * DAY)


def test_a_saved_ledger_loads_back_whole(env, monkeypatch):
    # Every structure the ledger saves must pass its own checks on load, or
    # the next save would drop it for good.
    monkeypatch.setattr(tokens, "RETENTION_S", 8 * DAY)
    backup, config, project = env
    now = time.time()
    old = now - 20 * DAY
    _log_lines(backup, (old - 100, "Switched from account 1 to 2"),
               (now - 50, "Moved slot: 2 (two@x) -> 3"))
    _write(project / "s.jsonl", [_user(old), _reply(old + 1, "m1", inp=100),
                                 _user(now - 10), _reply(now - 9, "m2", inp=1)])
    saved = _ledger(backup, config, clock=_clock(now))
    assert saved._hours and saved._requests and saved._events
    loaded = tokens.Ledger(backup, config_dir=config, clock=_clock(now))
    for name in ("_requests", "_hours", "_files", "_prompts", "_events"):
        assert getattr(loaded, name) == getattr(saved, name), name
    assert loaded.coverage() == saved.coverage()


def test_a_cache_from_an_older_version_is_rebuilt(env):
    backup, config, project = env
    now = time.time()
    _write(project / "s.jsonl", [_user(now - 10), _reply(now - 9, "m1", inp=42)])
    cache = backup / "cache" / tokens.CACHE_FILENAME
    cache.parent.mkdir()
    cache.write_text(json.dumps({"version": 2, "files": {}, "requests": [[1, 2]], "prompts": {}}))
    assert _ledger(backup, config).prompts()[0].sent == 42


def test_the_save_reserve_grows_with_the_rows_to_write(env):
    backup, config, project = env
    ledger = tokens.Ledger(backup, config_dir=config)
    empty = ledger._save_reserve_s()
    ledger._requests = [tokens._Request(0, 0, "s", None, "m", str(i), 1, 0, 0, 1) for i in range(100_000)]
    assert ledger._save_reserve_s() == pytest.approx(empty + 100_000 * tokens.SAVE_RESERVE_PER_REQUEST_S)


@pytest.mark.parametrize("n, text", [
    (812, "812"), (45_200, "45.2k"), (1_234_567, "1.2M"), (2_940_000_000, "2.9G"),
])
def test_human(n, text):
    assert tokens.human(n) == text


def test_short_model():
    assert tokens.short_model("claude-opus-5-5") == "opus 5.5"
    assert tokens.short_model(None) == "?"


# -- Re-crediting the transcript window -----------------------------------------


def _cache(backup):
    return backup / "cache" / tokens.CACHE_FILENAME


def _fail_write(*_args, **_kwargs):
    raise OSError("disk full")


def _window_ledger(env, now):
    """A scanned ledger whose rows lie inside the window: 5,150 sent, 5,000
    of them in b.jsonl."""
    backup, config, project = env
    _log_lines(backup, (now - 20 * DAY, "Switched from account 1 to 2"))
    _write(project / "a.jsonl", [_user(now - 20 * DAY + 10), _reply(now - 20 * DAY + 11, "m1", inp=100),
                                 _user(now - 2 * DAY), _reply(now - 2 * DAY + 1, "m2", inp=50)])
    _write(project / "b.jsonl", [_user(now - 3 * DAY), _reply(now - 3 * DAY + 1, "m3", inp=5000)])
    return _ledger(backup, config, clock=_clock(now))


def _refused(ledger, **kwargs):
    """Run the re-credit, check it saved nothing, and return its reason."""
    before = ledger.cache_path.read_bytes()
    result = ledger.recredit_window(**kwargs)
    assert result["saved"] is False and result["reason"], result
    assert ledger.cache_path.read_bytes() == before
    return result["reason"]


def test_recredit_window_equals_a_cold_read_of_the_window(env, monkeypatch):
    # A ledger read the old way: rows folded at eight days and credited
    # without the plain add the log shows now, prompts numbered differently,
    # bytes behind its offsets, and the add stored as a renumbering.
    backup, config, project = env
    now = time.time()
    tags = ROSTER.tags()
    monkeypatch.setattr(tokens, "RETENTION_S", 8 * DAY)
    first, last = (now - 25 * DAY, "Switched from account 1 to 2"), (now - 5 * DAY, "Switched from account 3 to 1")
    added = (now - 15 * DAY, "Added account 3: three@x (org: personal)")
    _log_lines(backup, first, last)
    edge = tokens._floor_hour(now - 30 * DAY) + 60  # in the hour before the window
    first_hour = edge + 3600  # in the window's first hour
    _write(project / "a.jsonl", [
        _user(edge), _reply(edge + 1, "m0", inp=7),
        _user(first_hour), _reply(first_hour + 1, "mS", inp=20000),
        _user(now - 20 * DAY), _reply(now - 20 * DAY + 1, "m1", inp=100),
        _user(now - 10 * DAY), _reply(now - 10 * DAY + 1, "m2", inp=1000),
        _tool_result(now - 10 * DAY + 5), _reply(now - 10 * DAY + 6, "m3", inp=2000),
        _user(now - 2 * DAY), _reply(now - 2 * DAY + 1, "m4", inp=10),
    ])
    agents = project / "a" / "subagents"
    agents.mkdir(parents=True)
    _write(agents / "agent-1.jsonl", [_user(now - 10 * DAY + 2), _reply(now - 10 * DAY + 3, "s1", inp=300)])
    stale = _ledger(backup, config, clock=_clock(now))
    history_from = stale.coverage().history_from
    [misread] = stale.span_totals([tokens.Span(tags["3"], now - 16 * DAY)], ROSTER)
    assert misread.sent == 0  # m2, m3 and s1 were folded onto slot 2

    raw = json.loads(_cache(backup).read_text(encoding="utf-8"))
    renumbered = {key: f"{key.rsplit(':', 1)[0]}:{int(key.rsplit(':', 1)[1]) + 3}" for key in raw["prompts"]}
    raw["prompts"] = {renumbered[key]: meta for key, meta in raw["prompts"].items()}
    raw["requests"] = [[*row[:3], renumbered.get(row[3], row[3]), *row[4:]] for row in raw["requests"]]
    for info in raw["files"].values():
        info["n"] += 3
    raw["events"].append(list(tokens._parse_event(f"{_stamp(added[0])}{added[1]}")._replace(kind="add")))
    _cache(backup).write_text(json.dumps(raw), encoding="utf-8")
    _log_lines(backup, first, added, last)
    _write(project / "a.jsonl", [_user(now - 60), _reply(now - 59, "m5", inp=1)], mode="a")
    monkeypatch.setattr(tokens, "RETENTION_S", 45 * DAY)

    stale = tokens.Ledger(backup, config_dir=config, clock=_clock(now))
    result = stale.recredit_window()
    assert result["saved"] is True, result
    start = tokens._floor_hour(now - 30 * DAY) + 3600
    assert stale._ingest_from == start
    assert (result["oldSent"], result["newSent"], result["daysFell"]) == (23410, 23411, 0)
    assert result["cellsKept"] == 1
    assert stale._hours == {tags["1"]: {tokens._hour_key(edge): [7, 5]}}
    assert stale.coverage().history_from == history_from
    cold = tokens.Ledger(backup / "cold", config_dir=config, log_path=backup / "claude-swap.log",
                         clock=_clock(now))
    cold._history_from = stale._history_from
    cold._ingest_from = stale._ingest_from
    cold.refresh(ROSTER, force=True)
    assert stale._requests == cold._requests
    assert stale._prompts == cold._prompts
    assert stale._files == cold._files
    assert stale._events == cold._events
    assert stale.coverage() == cold.coverage()
    spans = [tokens.Span(tag, start, fragment) for tag in tags.values() for fragment in (None, "opus")]
    assert stale.span_totals(spans, ROSTER) == cold.span_totals(spans, ROSTER)
    assert stale.totals(start, ROSTER) == cold.totals(start, ROSTER)
    [moved] = stale.span_totals([tokens.Span(tags["3"], now - 16 * DAY)], ROSTER)
    assert moved.sent == 1000 + 2000 + 300


def test_recredit_window_refuses_when_a_transcript_cannot_be_read(env):
    if sys.platform == "win32" or os.geteuid() == 0:
        pytest.skip("needs file permissions that bind this user")
    ledger = _window_ledger(env, time.time())
    target = env[2] / "a.jsonl"
    target.chmod(0)
    try:
        assert "could not be read" in _refused(ledger)
    finally:
        target.chmod(0o600)


def test_recredit_window_refuses_when_a_folder_cannot_be_read(env):
    if sys.platform == "win32" or os.geteuid() == 0:
        pytest.skip("needs file permissions that bind this user")
    backup, config, project = env
    now = time.time()
    _write(project / "a.jsonl", [_user(now - 2 * DAY), _reply(now - 2 * DAY + 1, "m1", inp=100_000)])
    agents = project / "a" / "subagents"
    agents.mkdir(parents=True)
    _write(agents / "agent-1.jsonl", [_user(now - 2 * DAY + 2), _reply(now - 2 * DAY + 3, "s1", inp=10)])
    ledger = _ledger(backup, config, clock=_clock(now))
    agents.chmod(0)
    try:
        assert "could not be read" in _refused(ledger)
    finally:
        agents.chmod(0o700)


def test_recredit_window_refuses_any_loss(env):
    # Half a percent of the window gone is still tokens that exist nowhere else.
    backup, config, project = env
    now = time.time()
    _write(project / "a.jsonl", [_user(now - 2 * DAY), _reply(now - 2 * DAY + 1, "m1", inp=9950)])
    _write(project / "b.jsonl", [_user(now - 3 * DAY), _reply(now - 3 * DAY + 1, "m2", inp=50)])
    ledger = _ledger(backup, config, clock=_clock(now))
    (project / "b.jsonl").unlink()
    assert "found less" in _refused(ledger)


def test_recredit_window_refuses_account_changes_read_in_another_time_zone(env):
    # Log stamps carry no zone: read in another one, a stored switch would move.
    if sys.platform == "win32":
        pytest.skip("no time.tzset")
    backup, config, project = env
    with pytest.MonkeyPatch.context() as zone:
        try:
            zone.setenv("TZ", "EST5")
            time.tzset()
            ledger = _window_ledger(env, time.time())
            zone.setenv("TZ", "UTC0")
            time.tzset()
            assert "time zone" in _refused(ledger)
        finally:
            zone.undo()
            time.tzset()


def test_recredit_window_refuses_when_a_transcript_is_gone(env):
    # Tokens sent since the last scan do not hide the loss.
    backup, config, project = env
    now = time.time()
    _window_ledger(env, now)
    (project / "b.jsonl").unlink()
    _write(project / "c.jsonl", [_user(now + 1000), _reply(now + 1001, "m9", inp=9000)])
    later = tokens.Ledger(backup, config_dir=config, clock=_clock(now + 3600))
    assert "found less" in _refused(later)
    assert sum(p.sent for p in later.prompts(roster=ROSTER)) == 5150


def test_recredit_window_refuses_when_an_account_change_is_gone_from_the_log(env):
    backup, config, project = env
    ledger = _window_ledger(env, time.time())
    (backup / "claude-swap.log").write_text("", encoding="utf-8")
    assert "missing from the log" in _refused(ledger)


def test_recredit_window_refuses_while_another_process_holds_the_ledger(env):
    ledger = _window_ledger(env, time.time())
    lock = FileLock(ledger.lock_path)
    assert lock.acquire(timeout=1)
    try:
        assert _refused(ledger, lock_timeout=0.1) == "ledger busy"
    finally:
        lock.release()


def test_recredit_window_refuses_when_rows_could_fold_during_the_read(env, monkeypatch):
    # The read credits by an empty roster: a row it folded would lose its account.
    ledger = _window_ledger(env, time.time())
    monkeypatch.setattr(tokens, "RETENTION_S", 8 * DAY)
    assert "less than the window" in _refused(ledger)


def test_recredit_window_refuses_rows_older_than_the_fold_line(env):
    backup, config, project = env
    now = time.time()
    _window_ledger(env, now)
    raw = json.loads(_cache(backup).read_text(encoding="utf-8"))
    raw["ingestFrom"] = now - 50 * DAY
    _cache(backup).write_text(json.dumps(raw), encoding="utf-8")
    ledger = tokens.Ledger(backup, config_dir=config, clock=_clock(now))
    assert "fold line" in _refused(ledger)


def test_recredit_window_keeps_the_cache_when_the_save_fails(env, monkeypatch):
    now = time.time()
    ledger = _window_ledger(env, now)
    _write(env[2] / "c.jsonl", [_user(now - 50), _reply(now - 49, "m9", inp=9000)])
    monkeypatch.setattr(tokens, "atomic_write_bytes", _fail_write)
    assert _refused(ledger) == "save failed"
    assert sum(p.sent for p in ledger.prompts(roster=ROSTER)) == 5150  # not the re-read's 14,150


def test_recredit_window_refuses_a_ledger_that_was_never_scanned(env):
    backup, config, project = env
    ledger = tokens.Ledger(backup, config_dir=config)
    result = ledger.recredit_window()
    assert (result["saved"], result["reason"]) == (False, "never scanned")
    assert not ledger.cache_path.exists()
