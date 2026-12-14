"""This machine's token history, taken over from the fork build A3.

A3 (fork-hotfix 45c3d66) keeps the token ledger in
``cache/tokens_ledger.fork.json``, layout version 4, and the usage readings
in ``cache/usage_readings/``. This build keeps both in the backup root's
``history/`` (``tokens.py``, ``usage_readings.py``). Without
``history/tokens.json``, the first load of the default profile's ledger
builds it from A3's ledger (:func:`adopt`). A3's readings files are copied
into ``history/`` by that load or by the recorder's first pass, whichever
comes first, and only while ``history/`` holds no readings state
(:func:`copy_readings`).

Neither source is written to, so reinstalling A3 finds both as it left
them. A ledger file whose content is not A3's version 4 is renamed aside,
as A3 renames one (``.unusable-<mtime>``), and one of a later version is
left alone; the ledger is then built from the transcripts, as without A3's
file. A load whose takeover fails otherwise, an I/O or permission error
reading A3's file included, or that finds the ledger's lock held before
``history/tokens.json`` exists, neither scans nor saves, so a later load
tries again: a ledger built from the transcripts meanwhile would keep A3's
from ever being taken over.

In ``cswap list`` and ``cswap status`` the ledger is loaded in the daemon
thread of ``tokens.start_scan``, beside the usage fetch. A command that
ends during the takeover, on Ctrl-C or an error, stops that thread where
it is rather than wait for it: a write it had begun leaves its temp file
in ``history/``, unread, and a later load or recorder pass redoes what did
not finish. While the load copies A3's readings it holds the recorder's
lock, so that command's recorder pass can find the lock held and leave its
rows to a later pass.

What the ledger carries over
----------------------------
The scan state (``scannedAt``, ``ingestFrom``, ``historyFrom``,
``modelsFrom``, ``pendingUntil``, ``pendingBytes``), the raw requests,
prompts and account events, the hourly sums per model and the stored
5-hour windows. A3 stores them in the layout this build reads and checks
them alike on load: an entry of the wrong shape is dropped, and a dropped
row or sum moves ``historyFrom`` to the last save, which the built file's
modification time keeps as A3's.

A fork build from before plain adds counted stored a plain
``Added account N:`` line in that ledger as an ``add`` event, which only
renumbers, and A3 read the line again as ``addlive``; such an ``add`` event
is dropped, so the add is replayed once (:func:`_without_replaced_adds`).

A3 also keeps ``unsplit`` hours, sent and received tokens per hour with no
model, before its ``modelsFrom``; this build's layout has no such sums.
Each becomes a cell of the model ``?`` in the hourly sums, its sent tokens,
cache tokens included, as input and its received tokens as output, so
every total over all models stays A3's while the cache split of those
hours is unknown (:func:`_take_unsplit`). ``modelsFrom`` is carried no
earlier than the hour after the newest of them, as A3 loads it, so a sum
restricted to a model, and the cache counts of any sum
(``token_series.Window``), that reach back before it stay lower bounds.
This build drops ``modelsFrom`` where there is no history start, so when
A3 saved its ledger before its first complete read, with no
``historyFrom``, taking unsplit hours over moves the history start to A3's
last save. A damaged unsplit hour is left out and moves ``historyFrom``
there too, as A3 marks a loss; so does damage in the hourly sums an
unsplit hour joins, which are replaced while the unsplit hour still
counts, as A3 drops them and keeps it.

A3's read offsets are not carried. This build's entry for a transcript also
names its session, when it begins and its ``session-owner`` record, which A3
never read, and the ledger's sessions and copies come from reading each
transcript from its start. So, as after a damaged session state, every
transcript modified since ``ingestFrom`` is read again from its start,
within each refresh's budget, and each request counts once by message id.
Until that read ends, a figure whose span starts before the newest
transcript not yet read again is a lower bound.

The token modules are imported inside the functions, so importing this
module loads none of them (the import rule in docs/architecture.md).
"""

from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path

from claude_swap.fsutil import atomic_write_bytes, make_private_dir
from claude_swap.locking import FileLock
from claude_swap.paths import get_history_dir

_logger = logging.getLogger("claude-swap")

# A3's ledger in the backup root's cache/, and the layout version it writes.
LEDGER_FILENAME = "tokens_ledger.fork.json"
LEDGER_VERSION = 4
# A3's readings folder in cache/: month files named as this build names them,
# and the state file this build names usage-state.json.
READINGS_DIRNAME = "usage_readings"
READINGS_STATE_FILENAME = "state.json"
_MONTH_FILE = re.compile(r"usage-([0-9]{4})-(0[1-9]|1[0-2])\.jsonl")
# The ledger keys A3's version 4 stores as this build does.
_CARRIED = (
    "scannedAt", "ingestFrom", "historyFrom", "modelsFrom", "pendingUntil", "pendingBytes",
    "requests", "prompts", "events", "hours", "windows",
)
# The model key of A3's unsplit hours in this build's hourly sums, as
# tokens._add_request names a request without a model.
_NO_MODEL = "?"


def adopt(backup_root: Path, cache_path: Path, lock_path: Path) -> bool:
    """Build the default profile's ledger file ``cache_path`` from A3's
    ledger when it does not exist, then copy A3's usage readings.

    Takes the ledger's lock ``lock_path`` without waiting: a process that
    holds it is scanning or taking over the ledger itself. Never raises; an
    error is logged. Returns False when A3's ledger may still be taken over
    by a later load: taking it over failed, or the lock was held and
    ``cache_path`` does not exist. The caller then neither scans nor saves
    (module docstring).
    """
    try:
        taken = _adopt_ledger(backup_root, cache_path, lock_path)
    except Exception as exc:  # noqa: BLE001 - see docstring
        taken = False
        _logger.warning("A3 token ledger not taken over: %s", type(exc).__name__)
        _logger.debug("A3 token ledger not taken over", exc_info=True)
    try:
        _adopt_readings(backup_root)
    except Exception as exc:  # noqa: BLE001 - the recorder's next pass copies them
        _logger.warning("A3 usage readings not copied: %s", type(exc).__name__)
        _logger.debug("A3 usage readings not copied", exc_info=True)
    return taken


def _adopt_ledger(backup_root: Path, cache_path: Path, lock_path: Path) -> bool:
    """:func:`adopt`'s ledger part, without its guard; False while the
    holder of the ledger's lock has built no ledger file."""
    source = backup_root / "cache" / LEDGER_FILENAME
    if os.path.lexists(cache_path) or not os.path.lexists(source):
        return True
    # Before the lock, which would create the folder with the umask's mode.
    make_private_dir(cache_path.parent)
    lock = FileLock(lock_path, timeout=0)
    if not lock.acquire(timeout=0):
        if os.path.lexists(cache_path):
            return True
        _logger.info("A3 token ledger not taken over yet: its lock is held")
        return False
    try:
        if os.path.lexists(cache_path):
            return True  # built by another process meanwhile
        # Another OSError than a missing file says nothing of the content: it
        # reaches adopt, and the load holds (module docstring).
        try:
            stat = source.stat()
            content = source.read_bytes()
        except FileNotFoundError:
            return True
        try:
            raw = json.loads(content)
        except (ValueError, RecursionError):
            raw = None
        from claude_swap import tokens

        version = raw.get("version") if isinstance(raw, dict) else None
        if version != LEDGER_VERSION:
            if tokens._is_number(version) and version > LEDGER_VERSION:
                _logger.warning("A3 token ledger of a later version: not taken over, left alone")
            else:
                _set_aside(source)
            return True
        data: dict = {"version": tokens.CACHE_VERSION}
        for key in _CARRIED:
            if key in raw:
                data[key] = raw[key]
        if "events" in raw:
            data["events"] = _without_replaced_adds(raw["events"])
        _take_unsplit(raw.get("unsplit"), data, stat.st_mtime)
        data.update(files={}, sessions={}, copies={})
        atomic_write_bytes(cache_path, json.dumps(data, separators=(",", ":")).encode("utf-8"))
        try:
            os.utime(cache_path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        except OSError as exc:
            # A dropped entry then moves historyFrom to this save instead.
            _logger.debug("A3 token ledger time not kept: %s", type(exc).__name__)
        _logger.info("A3 token ledger taken over as %s/%s", cache_path.parent.name, cache_path.name)
        return True
    finally:
        lock.release()


def _without_replaced_adds(events: object) -> object:
    """A3's account events without each ``add`` event of a log line that
    they also hold as an ``addlive`` event (module docstring). Events of the
    wrong shape stay, for the ledger's load to drop."""
    if not isinstance(events, list):
        return events
    from claude_swap import tokens

    live = {(row[0], row[2]) for row in events if tokens._valid_event(row) and row[1] == "addlive"}
    return [
        row for row in events
        if not (tokens._valid_event(row) and row[1] == "add" and (row[0], row[2]) in live)
    ]


def _take_unsplit(unsplit: object, data: dict, saved_at: float) -> None:
    """Add A3's ``unsplit`` hours to the hourly sums ``data`` carries, as
    cells of the model ``?``, and move ``modelsFrom`` and, for a damaged
    entry or a ledger with no history start, ``historyFrom`` as the module
    docstring says. ``saved_at`` is when A3 last saved its ledger.

    Where the hourly sums an unsplit hour joins are of another shape (the
    sums, a slot's hours, the hour's models or its ``?`` cell), they are
    replaced, as the load would drop them, and count as damaged: the
    unsplit hour still counts, as in A3's own sums."""
    if unsplit is None:
        return
    from claude_swap import tokens

    lost = not isinstance(unsplit, dict)
    hours = data.get("hours")
    if hours is None:
        hours = {}
    elif not isinstance(hours, dict):
        hours, lost = {}, True
    hours = {tag: dict(cells) if isinstance(cells, dict) else cells for tag, cells in hours.items()}
    taken: dict[str, dict[str, list[int]]] = {}
    for tag, cells in unsplit.items() if isinstance(unsplit, dict) else ():
        if not isinstance(cells, dict):
            lost = True
            continue
        for key, cell in cells.items():
            if not (type(key) is str and tokens._HOUR_KEY.fullmatch(key) and tokens._valid_counts(cell, 2)):
                lost = True
                continue
            target = hours.setdefault(tag, {})
            if not isinstance(target, dict):
                target = hours[tag] = {}
                lost = True
            models = target.get(key, {})
            if not isinstance(models, dict):
                models, lost = {}, True
            no_model = models.get(_NO_MODEL, [0, 0, 0, 0])
            if not tokens._valid_counts(no_model, 4):
                no_model, lost = [0, 0, 0, 0], True
            sent, received = cell
            counts = [no_model[0] + sent, no_model[1], no_model[2], no_model[3] + received]
            target[key] = {**models, _NO_MODEL: counts}
            taken.setdefault(tag, {})[key] = cell
    data["hours"] = hours
    # A time of another shape stays as it is, for the load to forget the
    # scan state as A3 does.
    newest = tokens.Ledger._after_newest_hour(taken)
    models_from = data.get("modelsFrom")
    if newest and (models_from is None or tokens._is_time(models_from)):
        data["modelsFrom"] = max(models_from or 0.0, newest)
    history_from = data.get("historyFrom")
    moved = lost or (bool(taken) and history_from is None)
    if moved and (history_from is None or tokens._is_time(history_from)):
        data["historyFrom"] = max(history_from or 0.0, saved_at)


def _set_aside(source: Path) -> None:
    """Rename A3's ledger file whose content is not its version 4, as A3
    renames one it cannot read, so nothing tries it again."""
    try:
        stamp = source.stat().st_mtime_ns
        os.rename(source, source.with_name(f"{source.name}.unusable-{stamp}"))
    except FileNotFoundError:
        return
    except OSError as exc:
        _logger.warning("A3 token ledger unreadable and not moved aside: %s", type(exc).__name__)
        return
    _logger.warning("A3 token ledger unreadable, moved aside as %s.unusable-%s", source.name, stamp)


def _adopt_readings(backup_root: Path) -> None:
    """Copy A3's readings under the recorder's lock, taken without waiting:
    a recorder that holds it copies them itself before it writes."""
    if not _readings_due(backup_root):
        return
    from claude_swap import usage_readings

    history = get_history_dir(backup_root)
    make_private_dir(history)
    lock = FileLock(history / usage_readings.LOCK_FILENAME, timeout=0)
    if not lock.acquire(timeout=0):
        return
    try:
        copy_readings(backup_root)
    finally:
        lock.release()


def _readings_due(backup_root: Path) -> bool:
    """Whether ``history/`` holds no readings state yet and A3's folder exists."""
    from claude_swap import usage_readings

    state = get_history_dir(backup_root) / usage_readings.STATE_FILENAME
    return not os.path.lexists(state) and (backup_root / "cache" / READINGS_DIRNAME).is_dir()


def copy_readings(backup_root: Path) -> bool:
    """Copy A3's month files and state into ``history/`` unless its readings
    state exists there; the caller holds the recorder's lock.

    A month file already there is kept, a copy a stopped pass made, and the
    state is copied last, once every month file is there, so a pass that
    stops partway is completed by the next one. A file that cannot be read
    is logged and left out. Returns False when a copy could not be written:
    the pass stops before the state, and the recorder writes nothing in it,
    since its state would mark the copy done. Never raises.
    """
    try:
        if not _readings_due(backup_root):
            return True
        from claude_swap import usage_readings

        source = backup_root / "cache" / READINGS_DIRNAME
        history = get_history_dir(backup_root)
        names = sorted(os.listdir(source))
        make_private_dir(history)
        for name in names:
            if _MONTH_FILE.fullmatch(name) and not os.path.lexists(history / name):
                if not _copy(source / name, history / name):
                    return False
        if READINGS_STATE_FILENAME in names:
            return _copy(source / READINGS_STATE_FILENAME, history / usage_readings.STATE_FILENAME)
        return True
    except Exception as exc:  # noqa: BLE001 - recording goes on without the copy
        _logger.warning("A3 usage readings not copied: %s", type(exc).__name__)
        _logger.debug("A3 usage readings not copied", exc_info=True)
        return True


def _copy(source: Path, target: Path) -> bool:
    """Copy one file by temp file and rename, readable by this user only;
    False when the copy cannot be written, True when it is done or the
    source cannot be read. A3 caps a month file near 128 MB, which bounds
    what is held at once."""
    try:
        content = source.read_bytes()
    except OSError as exc:
        _logger.warning("A3 usage readings file %s not read: %s", source.name, type(exc).__name__)
        return True
    try:
        atomic_write_bytes(target, content)
    except OSError as exc:
        _logger.warning("A3 usage readings file %s not copied: %s", source.name, type(exc).__name__)
        return False
    return True
