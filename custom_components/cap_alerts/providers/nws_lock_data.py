"""The lock records of one NWS entry on disk, read back whatever state they are in (#316).

An entry in local mode asks NWS about zones around an offset position, and
the offsets it has drawn are its lock records (``nws_offset.py``). They are
kept between restarts because each one kept is a place whose offset is not
drawn again: a place seen through two offsets is narrowed to where the two
could both have come from, and every further one narrows it more. Losing
the file costs one such draw at every place the entry returns to, so a
damaged file is repaired here and never thrown away whole.

One file per config entry, ``.storage/cap_alerts.<entry_id>.nws_locks``,
written through Home Assistant's ``Store``: atomically, readable by the
owner only, coalesced after a short delay, and flushed when Home Assistant
stops. It is read here and not by ``Store``, because ``Store`` answers a
file that is not valid JSON by setting the whole of it aside and raising a
repair that advises restoring from backup. What this does with a file:

* a record that could not have been made (a damaged number, a missing one,
  an offset too small to hide anything) is left out and the rest are kept;
* a file that no longer reads as a document (cut short, overwritten in
  part) has every record still written whole recovered from its text;
* a file larger than any lock record file is read as far as the ceiling;
* a file written by a newer version is not guessed at: the entry starts
  with no records;
* a file that cannot be opened is reported, and the entry starts with no
  records.

Whenever anything was left out, the repaired set is written back at once,
so the file on disk is whole again, and one warning says what was done. The
warning carries counts and never a record: the records give the area away.
Nothing here raises for anything in the file.
"""

from __future__ import annotations

import json
import logging
import os
import stat
from pathlib import Path
from typing import Any, Final

from homeassistant.core import HomeAssistant, callback
from homeassistant.helpers.storage import Store

from ..const import DOMAIN
from .nws_offset import STORE_VERSION, LockStore

_LOGGER = logging.getLogger(__name__)

# The version of the wrapper ``Store`` writes. The records carry their own
# (``nws_offset.STORE_VERSION``), which is the one that decides how they read.
LOCK_STORAGE_VERSION: Final = 1
# A new record is made when a tracker leaves its hold, at most once a poll.
LOCK_SAVE_DELAY: Final = 10  # seconds
# 20,000 records are a little over a megabyte as written. Nothing longer than
# this is read, so a wrong or runaway file cannot ask for more memory.
MAX_LOCK_FILE_BYTES: Final = 8 * 1024 * 1024


def _joined(*problems: str | None) -> str | None:
    said = [problem for problem in problems if problem]
    return "; ".join(said) if said else None


def _parse(text: str, remember: bool) -> tuple[LockStore, str | None]:
    """The records in a file's text, repaired as far as they can be."""
    try:
        document = json.loads(text)
    except (ValueError, RecursionError):
        return LockStore.salvage(text, remember=remember)
    data = document.get("data") if isinstance(document, dict) else None
    if not isinstance(data, dict):
        return LockStore.salvage(text, remember=remember)
    version = data.get("version")
    if isinstance(version, bool) or not isinstance(version, int):
        return LockStore.salvage(text, remember=remember)
    if version != STORE_VERSION and version <= 0:
        return LockStore.salvage(text, remember=remember)
    if version == STORE_VERSION and not isinstance(data.get("records"), list):
        return LockStore.salvage(text, remember=remember)
    # This version's document, read record by record; or a newer version's,
    # which is reported and not guessed at.
    return LockStore.from_dict(data, remember=remember)


def _unread(remember: bool, problem: str) -> tuple[LockStore, str | None, bool]:
    """No records, for a file that was not read. It is not rewritten: what has
    not been seen may be whole."""
    return LockStore(remember=remember), f"{problem}; starting empty", False


def _load(path: Path, remember: bool) -> tuple[LockStore, str | None, bool]:
    """Read one file. Returns the records, what was wrong, and whether to rewrite.

    Runs in the executor: it reads the disk, and a full file takes a moment
    to check.
    """
    # Opened without waiting and read only if it is an ordinary file, as the
    # zone dataset is: a pipe left at the path would otherwise hold the
    # entry's setup for ever.
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_CLOEXEC", 0)
    try:
        descriptor = os.open(path, flags)
    except FileNotFoundError:
        return LockStore(remember=remember), None, False
    except OSError as err:
        return _unread(remember, f"the file could not be opened ({type(err).__name__})")
    try:
        ordinary = stat.S_ISREG(os.fstat(descriptor).st_mode)
        if ordinary:
            with os.fdopen(descriptor, "rb") as handle:
                descriptor = -1  # the handle closes it from here on
                stored = handle.read(MAX_LOCK_FILE_BYTES + 1)
    except OSError as err:
        return _unread(remember, f"the file could not be read ({type(err).__name__})")
    finally:
        if descriptor >= 0:
            os.close(descriptor)
    if not ordinary:
        return _unread(remember, "what is at the file's path is not a file")
    oversize = None
    if len(stored) > MAX_LOCK_FILE_BYTES:
        oversize = (
            "the file is larger than any lock record file, so only its start was read"
        )
    locks, problem = _parse(stored.decode("utf-8", "replace"), remember)
    return locks, _joined(oversize, problem), locks.changed or oversize is not None


class LockRecordFile:
    """One entry's lock records at ``.storage/cap_alerts.<entry_id>.nws_locks``."""

    def __init__(self, hass: HomeAssistant, entry_id: str) -> None:
        """Bind the entry's file; nothing is read until ``async_load``."""
        self._hass = hass
        self._store: Store[dict[str, Any]] = Store(
            hass,
            LOCK_STORAGE_VERSION,
            f"{DOMAIN}.{entry_id}.nws_locks",
            private=True,
            atomic_writes=True,
        )

    async def async_load(self, *, remember: bool = True) -> LockStore:
        """The entry's lock records, repaired if the file needed it. Never raises.

        ``remember`` is the entry's setting: with it off, only the record in
        force is kept. A repaired set is written back before this returns.
        """
        locks, problem, rewrite = await self._hass.async_add_executor_job(
            _load, Path(self._store.path), remember
        )
        if problem is not None:
            _LOGGER.warning(
                "NWS lock records in %s: %s. %d record(s) in use",
                self._store.key,
                problem,
                len(locks),
            )
        if rewrite:
            await self._store.async_save(locks.as_dict())
        return locks

    @callback
    def async_save_if_changed(self, locks: LockStore) -> bool:
        """Schedule a write if a record was made or taken up; say whether it was."""
        if not locks.changed:
            return False
        # Called at the time of writing, so the file holds the records as
        # they are then, and ``as_dict`` marks them saved.
        self._store.async_delay_save(locks.as_dict, LOCK_SAVE_DELAY)
        return True

    async def async_save_now(self, locks: LockStore) -> None:
        """Write at once if anything changed, for unload."""
        if locks.changed:
            await self._store.async_save(locks.as_dict())

    async def async_remove(self) -> None:
        """Delete the file, for an entry being removed."""
        await self._store.async_remove()
