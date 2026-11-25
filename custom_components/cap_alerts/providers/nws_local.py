"""What Home Assistant supplies an NWS entry so that it can run in local mode (#316).

The provider (``nws.py``) knows how to poll in local mode and holds nothing
of Home Assistant's. This module is the other half: for one config entry it
loads the entry's lock records from disk (``nws_lock_data.py``), hands the
provider the shared zone dataset (``nws_zone_data.py``) on each poll, writes
the lock records down when a poll has made or taken up one, and lets go of
everything when the entry is unloaded.

The dataset is not read at setup. It is read on the first poll, in the
executor, and a poll made without one fails with the reason; the provider
never falls back to asking by point.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from homeassistant.core import HomeAssistant, callback

from ..const import (
    CONF_GPS_LOC,
    CONF_LOCAL_ZONES,
    CONF_PROVIDER,
    CONF_REMEMBER_LOCKS,
    CONF_TRACKER_ENTITY,
    CONF_ZONE_ID,
)
from . import ProviderError
from .nws import LocalZones, NWSProvider
from .nws_lock_data import LockRecordFile
from .nws_offset import LockStore
from .nws_zone_data import ZoneDataUnavailableError, async_get_zone_data
from .nws_zones import ZoneSet


def local_mode(
    data: Mapping[str, Any], options: Mapping[str, Any]
) -> tuple[bool, bool]:
    """Whether an entry runs in local mode, and whether it remembers lock records.

    Local mode is for an NWS entry located by coordinates, fixed or a
    tracker's, with the option on. Both values are captured when the entry
    is set up, so a change to either needs a reload; the radius and the
    hysteresis are read on every poll and need none.
    """
    runs = (
        data.get(CONF_PROVIDER) == "nws"
        and bool(options.get(CONF_LOCAL_ZONES))
        and not data.get(CONF_ZONE_ID)
        and bool(data.get(CONF_GPS_LOC) or data.get(CONF_TRACKER_ENTITY))
    )
    return runs, bool(options.get(CONF_REMEMBER_LOCKS, True))


class NWSLocalHost:
    """One entry's zone data and lock records, for its provider."""

    def __init__(
        self, hass: HomeAssistant, entry_id: str, *, remember: bool = True
    ) -> None:
        """Bind to the entry; nothing is read until ``async_attach``."""
        self._hass = hass
        self._entry_id = entry_id
        self._remember = remember
        self._file = LockRecordFile(hass, entry_id)
        self._locks: LockStore | None = None
        self._provider: NWSProvider | None = None
        self._detached = False

    async def async_attach(self, provider: NWSProvider) -> None:
        """Load the lock records and give the provider what local mode needs.

        Never raises for anything in the file: a damaged one is repaired
        (``nws_lock_data.py``).
        """
        self._locks = await self._file.async_load(remember=self._remember)
        self._provider = provider
        provider.local = LocalZones(
            zones=self._async_zones,
            locks=self._locks,
            after_lock=self._async_lock_settled,
        )

    async def _async_zones(self) -> ZoneSet:
        """The dataset for this poll, read from disk if nobody holds it yet."""
        if self._detached:
            # A poll still running as the entry unloads must not take the
            # dataset up again: nothing would let go of it.
            raise ProviderError("NWS local mode: the entry is being unloaded")
        zone_data = async_get_zone_data(self._hass)
        try:
            zones = await zone_data.async_acquire(self._entry_id)
        except ZoneDataUnavailableError as err:
            raise ProviderError(str(err)) from err
        if self._detached:
            # The entry was unloaded while the file was being read.
            zone_data.release(self._entry_id)
            raise ProviderError("NWS local mode: the entry is being unloaded")
        return zones

    @callback
    def _async_lock_settled(self) -> None:
        """Schedule a write if the poll made a record or took up another."""
        if self._locks is not None and not self._detached:
            self._file.async_save_if_changed(self._locks)

    async def async_detach(self) -> None:
        """Write the lock records now and let go of the dataset, at unload."""
        self._detached = True
        if self._provider is not None:
            self._provider.local = None
        async_get_zone_data(self._hass).release(self._entry_id)
        if self._locks is not None:
            await self._file.async_save_now(self._locks)
