"""The one-off re-credit command (token_recredit.py), run in a temporary home."""

import json
import time

from claude_swap import paths, token_recredit, tokens
from tests.test_tokens import ROSTER, _log_lines, _reply, _user, _write


def _one_request_read(home):
    """One request in a transcript of the temporary home, read once, with an
    account change in the log that names an email."""
    project = home / ".claude" / "projects" / "-home-x-p"
    project.mkdir(parents=True)
    now = time.time()
    backup = paths.get_backup_root()
    backup.mkdir(parents=True)
    _log_lines(backup, (now - 200, "Added account 1: one@x (org: personal)"))
    _write(project / "s.jsonl", [_user(now - 100), _reply(now - 99, "m1", inp=40, cache_read=2)])
    tokens.Ledger(backup).refresh(ROSTER, force=True)


def _printed_line(capsys, home) -> dict:
    """The one line the command printed, checked to name no email or path."""
    [line] = capsys.readouterr().out.splitlines()
    assert "@" not in line and str(home) not in line
    return json.loads(line)


def test_the_command_re_credits_the_window_and_prints_its_counts(temp_home, capsys):
    _one_request_read(temp_home)
    assert token_recredit.main() == 0
    result = _printed_line(capsys, temp_home)
    assert (result["saved"], result["newSent"], result["events"]) == (True, 42, {"addlive": 1})


def test_the_command_exits_1_when_the_ledger_cannot_be_saved(temp_home, capsys, monkeypatch):
    _one_request_read(temp_home)

    def fail(*_args, **_kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(tokens, "atomic_write_bytes", fail)
    assert token_recredit.main() == 1
    assert _printed_line(capsys, temp_home)["reason"] == "save failed"


def test_a_failed_read_reports_its_kind_and_no_path(temp_home, capsys, monkeypatch):
    _one_request_read(temp_home)

    def fail(*_args, **_kwargs):
        raise OSError(f"{temp_home}/a@b")

    monkeypatch.setattr(tokens.Ledger, "_scan_all", fail)
    assert token_recredit.main() == 1
    assert _printed_line(capsys, temp_home)["reason"] == "failed: OSError"
