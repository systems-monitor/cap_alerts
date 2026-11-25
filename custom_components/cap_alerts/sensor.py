"""Sensor entities for CAP Alerts: count, last updated, and per-alert entities."""

from __future__ import annotations

import hashlib
from collections.abc import Set as AbstractSet
from datetime import datetime, timezone
from typing import Any

from homeassistant.components.sensor import (
    RestoreSensor,
    SensorDeviceClass,
    SensorEntity,
    SensorStateClass,
)
from homeassistant.config_entries import ConfigEntry
from homeassistant.const import EntityCategory
from homeassistant.core import HomeAssistant, callback
from homeassistant.helpers import entity_registry as er
from homeassistant.helpers.device_registry import DeviceInfo
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback
from homeassistant.helpers.update_coordinator import CoordinatorEntity
from homeassistant.util import slugify

from .const import CONF_PROVIDER, DOMAIN, INCIDENT_DEVICE_CLASS, PLATFORM_VERSION
from .coordinator import AlertsDataUpdateCoordinator
from .model import CAPAlert
from .normalize import count_by_onset
from .payload import UNRECORDED_ATTRIBUTES, fit_to_budget

# Every entity on this platform reads from the coordinator's cached data and
# never polls upstream itself, so there is no request concurrency to cap.
PARALLEL_UPDATES = 0


def _short_hash(unique_id: str) -> str:
    """Return the 8-char SHA-1 prefix used to disambiguate entity IDs (RFC §2.2)."""
    return hashlib.sha1(unique_id.encode()).hexdigest()[:8]


def _alert_object_id(unique_id: str, event: str) -> str:
    """Build the collision-proof object_id for an alert entity."""
    return f"cap_alert_{slugify(event)}_{_short_hash(unique_id)}"


def _classify_sync(
    current_ids: set[str],
    tracked_ids: set[str],
    grace_ids: AbstractSet[str],
) -> tuple[set[str], set[str]]:
    """Compute (to_add, to_remove) sets for one coordinator cycle.

    `grace_ids` are tracked IDs hydrated from the registry that no fetch has
    settled yet; they are exempted from removal on this cycle.
    """
    to_add = current_ids - tracked_ids
    to_remove = (tracked_ids - current_ids) - grace_ids
    return to_add, to_remove


async def async_setup_entry(
    hass: HomeAssistant,
    entry: ConfigEntry,
    async_add_entities: AddConfigEntryEntitiesCallback,
) -> None:
    """Set up CAP Alerts sensor entities."""
    coordinator: AlertsDataUpdateCoordinator = entry.runtime_data

    # Static diagnostic sensors
    async_add_entities(
        [CountSensor(coordinator, entry), LastUpdatedSensor(coordinator, entry)]
    )
    # A provider that delivers every alert within a radius of the entry's
    # position, and places each one (#316), says so with ``places_alerts``.
    # The one count then becomes three: at the position (``CountSensor``,
    # which keeps its meaning), nearby, and both. The two extra sensors exist
    # only while the entry's provider places alerts; a change of that reloads
    # the entry.
    extra_counts = (NearbyCountSensor, AreaCountSensor)
    if getattr(coordinator.provider, "places_alerts", False):
        async_add_entities([kind(coordinator, entry) for kind in extra_counts])
    else:
        registry = er.async_get(hass)
        for kind in extra_counts:
            stale = registry.async_get_entity_id(
                "sensor", DOMAIN, f"{entry.entry_id}_{kind.unique_suffix}"
            )
            if stale is not None:
                registry.async_remove(stale)

    # Dynamic alert entities
    tracked: dict[str, AlertEntity] = {}
    ent_reg = er.async_get(hass)

    # Hydrate tracked set from entity registry on startup and re-add them
    # to the platform so they can write state. Without this, hydrated
    # entities block creation of new entities for the same alert ID but
    # never become platform-registered, leaving them unavailable.
    provider = entry.data[CONF_PROVIDER]
    alert_prefix = f"{entry.entry_id}_{provider}_"
    for ent in er.async_entries_for_config_entry(ent_reg, entry.entry_id):
        if not ent.unique_id.startswith(alert_prefix):
            continue
        alert_id = ent.unique_id.removeprefix(alert_prefix)
        tracked[alert_id] = AlertEntity(coordinator, entry, alert_id)
    if tracked:
        async_add_entities(list(tracked.values()))

    @callback
    def _sync_alert_entities() -> None:
        # No fetch has landed yet: at boot the platform loads before the first
        # one (#404), and "no data" says nothing about which alerts are gone.
        alerts_by_id = coordinator.data
        if alerts_by_id is None:
            return
        current_ids = set(alerts_by_id)
        tracked_ids = set(tracked)

        # Hydrated entities stay until the store settles them, which takes a
        # second fetch rather than a second update: a stream rebuild a minute
        # after boot can't recover what the seed backfill missed (#252).
        to_add, to_remove = _classify_sync(
            current_ids, tracked_ids, coordinator.boot_pending_ids
        )

        # Additions: batched single call
        if to_add:
            new_entities: list[AlertEntity] = []
            for alert_id in to_add:
                entity = AlertEntity(coordinator, entry, alert_id)
                tracked[alert_id] = entity
                new_entities.append(entity)
            async_add_entities(new_entities)

        # Removals wait while the coordinator holds events through startup:
        # a held ``incident_removed`` names this entity, and a device, area or
        # label trigger only matches it while it is still registered (#361).
        # The re-sync after the drain removes whatever is still gone by then.
        if to_remove and coordinator.holding_events:
            coordinator.async_after_held_events(_sync_alert_entities)
            return

        # Removals: idempotent — check the registry before calling async_remove
        for alert_id in to_remove:
            removed: AlertEntity | None = tracked.pop(alert_id, None)
            if removed is None:
                continue
            if ent_reg.async_get(removed.entity_id):
                ent_reg.async_remove(removed.entity_id)

    unsub = coordinator.async_add_listener(_sync_alert_entities)
    entry.async_on_unload(unsub)
    _sync_alert_entities()


class _CAPAlertsEntity(CoordinatorEntity[AlertsDataUpdateCoordinator], SensorEntity):
    """Base class for CAP Alerts entities."""

    _attr_has_entity_name = True

    def __init__(
        self,
        coordinator: AlertsDataUpdateCoordinator,
        entry: ConfigEntry,
    ) -> None:
        super().__init__(coordinator)
        self._entry = entry

    @property
    def device_info(self) -> DeviceInfo:
        return self.coordinator.device_info

    @property
    def available(self) -> bool:
        """Unavailable until the entry's first fetch lands (issue #404).

        At boot the platforms load before that fetch, and an entity reading no
        data would otherwise pass through ``unknown`` (or a count of 0) on the
        way to its real state, a change a state automation could act on.
        """
        return super().available and self.coordinator.data is not None


def _placement(
    coordinator: AlertsDataUpdateCoordinator,
) -> dict[str, float | None] | None:
    """Each alert's distance from the entry's position, by alert ID.

    A provider that places its alerts (#316) keeps this as ``placement``:
    kilometres, 0 for an alert that applies at the position, ``None`` for one
    it could not place. ``None`` as a whole for a provider that does not
    place alerts, and for one that does and has not polled yet.
    """
    placement: dict[str, float | None] | None = getattr(
        getattr(coordinator, "provider", None), "placement", None
    )
    return placement


def _here_and_nearby(
    coordinator: AlertsDataUpdateCoordinator,
) -> tuple[list[CAPAlert], list[CAPAlert]] | None:
    """The entry's alerts as those at the position and those nearby.

    An alert that could not be placed counts as at the position: it may be
    for it, and counting it nearby would let a count of zero say that nothing
    is. ``None`` when the entry's alerts are not placed at all.
    """
    placement = _placement(coordinator)
    if placement is None:
        return None
    here: list[CAPAlert] = []
    nearby: list[CAPAlert] = []
    for alert in (coordinator.data or {}).values():
        (nearby if placement.get(alert.id) else here).append(alert)
    return here, nearby


def _at_position(coordinator: AlertsDataUpdateCoordinator) -> list[CAPAlert] | None:
    """The alerts that apply at the position.

    All of them for a provider that does not place alerts. For one that does:
    those placed at the position, and ``None`` until it has polled. Alerts
    restored at startup are not placed yet, and counting every one of them
    as at the position would raise a count for an alert two counties away
    on every restart.
    """
    placed = _here_and_nearby(coordinator)
    if placed is not None:
        return placed[0]
    if getattr(getattr(coordinator, "provider", None), "places_alerts", False):
        return None
    return list((coordinator.data or {}).values())


def _breakdown(alerts: list[CAPAlert] | None) -> dict[str, int]:
    if alerts is None:
        return {}
    active, upcoming = count_by_onset(alerts, datetime.now(timezone.utc))
    return {"active": active, "upcoming": upcoming}


class CountSensor(_CAPAlertsEntity):
    """Sensor showing the number of active alerts.

    For an entry whose provider places alerts, and so holds every alert
    within a radius, this is the number that apply at the position: what the sensor
    has always meant, so an automation on it keeps its meaning when the
    entry is switched to local mode.
    """

    _attr_entity_category = EntityCategory.DIAGNOSTIC
    _attr_state_class = SensorStateClass.MEASUREMENT
    _attr_translation_key = "alert_count"
    unique_suffix = "count"

    def __init__(
        self,
        coordinator: AlertsDataUpdateCoordinator,
        entry: ConfigEntry,
    ) -> None:
        super().__init__(coordinator, entry)
        self._attr_unique_id = f"{entry.entry_id}_{self.unique_suffix}"

    @property
    def native_value(self) -> int | None:
        counted = _at_position(self.coordinator)
        return None if counted is None else len(counted)

    @property
    def extra_state_attributes(self) -> dict[str, int]:
        """Break the total down into alerts in force now vs. still to start.

        The state stays the total (issue #99): templates already key off it,
        so the breakdown rides along as attributes rather than changing what
        the number means. Recomputed on read against the wall clock, so an
        upcoming alert crosses over at the next poll rather than waiting for
        the feed to restate it.
        """
        return _breakdown(_at_position(self.coordinator))


class NearbyCountSensor(CountSensor):
    """Alerts within the radius that do not apply at the position (#316).

    Unknown until the entry has polled: alerts restored at startup have not
    been placed yet.
    """

    _attr_translation_key = "nearby_alert_count"
    unique_suffix = "count_nearby"

    @property
    def native_value(self) -> int | None:
        placed = _here_and_nearby(self.coordinator)
        return None if placed is None else len(placed[1])

    @property
    def extra_state_attributes(self) -> dict[str, int]:
        placed = _here_and_nearby(self.coordinator)
        return _breakdown(None if placed is None else placed[1])


class AreaCountSensor(CountSensor):
    """Every alert within the radius, at the position or nearby (#316)."""

    _attr_translation_key = "area_alert_count"
    unique_suffix = "count_area"

    @property
    def native_value(self) -> int | None:
        return len(self.coordinator.data or {})

    @property
    def extra_state_attributes(self) -> dict[str, int]:
        return _breakdown(list((self.coordinator.data or {}).values()))


class LastUpdatedSensor(_CAPAlertsEntity, RestoreSensor):
    """When the alert set last changed: an alert issued, updated or ended.

    Not the last poll (issue #323). A poll that changes nothing is the absence
    of a cause to Home Assistant, and a timestamp that moved on every one
    wrote a recorder row and an Activity row per poll per entry, all saying
    so. The poll time is on the count sensor's ``last_reported``, which
    advances on an unchanged write (in templates and the recorder; the REST
    and websocket state keep the last real change's value, since core's
    cached state JSON is not refreshed by an unchanged write), and in
    diagnostics as ``last_success``; a failed poll makes the entry
    unavailable. Restored across a restart, or a quiet entry would
    read unknown until something happened.
    """

    _attr_entity_category = EntityCategory.DIAGNOSTIC
    _attr_device_class = SensorDeviceClass.TIMESTAMP
    _attr_translation_key = "last_updated"

    def __init__(
        self,
        coordinator: AlertsDataUpdateCoordinator,
        entry: ConfigEntry,
    ) -> None:
        super().__init__(coordinator, entry)
        self._attr_unique_id = f"{entry.entry_id}_last_updated"

    async def async_added_to_hass(self) -> None:
        """Seed the coordinator from the saved state when it has none yet.

        The store starts empty at boot, so a change before the restart is only
        known here. A change the coordinator saw since boot is newer than
        anything saved, and keeps.
        """
        await super().async_added_to_hass()
        if self.coordinator.last_change_time is not None:
            return
        saved = await self.async_get_last_sensor_data()
        if saved is not None and isinstance(saved.native_value, datetime):
            self.coordinator.last_change_time = saved.native_value

    @property
    def native_value(self) -> datetime | None:
        return self.coordinator.last_change_time

    @callback
    def _handle_coordinator_update(self) -> None:
        """Write under the cycle's context, so Activity can name the cause (#310).

        This is the one entity whose changes Activity lists: the count sensor
        has a state class and an alert entity a device class logbook takes as
        numeric, so both are continuous to it and get no rows. Logbook names
        the first row it saw with a context as the cause of the rest, hidden
        rows included, and listeners run in no order Home Assistant promises
        (core 2026.4 wrote the count before this sensor), so a hidden write
        must not take the context either: it could be the origin this row is
        traced to. Set right before the write rather than when the cycle
        began, since Home Assistant honours a context set on an entity within
        the last 5 s and a slow fetch takes longer. The first write on being
        added takes none; logbook never shows it.
        """
        self.async_set_context(self.coordinator.cycle_context)
        super()._handle_coordinator_update()


class AlertEntity(_CAPAlertsEntity):
    """Sensor representing a single active weather alert."""

    # Not a ``SensorDeviceClass`` member: core sets custom classes aside before
    # it validates, which ``tests/test_device_class_binding.py`` pins (#277).
    _attr_device_class = INCIDENT_DEVICE_CLASS  # type: ignore[assignment]
    # Keeps the providers' verbatim ``<parameter>`` catch-all (#150) and the
    # per-area geocode container (#245) out of history — and, because the
    # recorder measures its ceiling against the recorded set, out of the
    # attribute budget as well. Both stay on the live state.
    _unrecorded_attributes = UNRECORDED_ATTRIBUTES

    def __init__(
        self,
        coordinator: AlertsDataUpdateCoordinator,
        entry: ConfigEntry,
        alert_id: str,
    ) -> None:
        super().__init__(coordinator, entry)
        self._alert_id = alert_id
        provider = entry.data[CONF_PROVIDER]
        self._attr_unique_id = f"{entry.entry_id}_{provider}_{alert_id}"

    async def async_added_to_hass(self) -> None:
        """Release the store's parked events once this entity is in place.

        ``incident_created`` for a first sighting waits in the store until the
        entity it names exists (issue #249). Home Assistant writes the first
        state synchronously right after this method returns, so the release is
        scheduled one loop turn out rather than called here: a ``@callback``
        bus listener that reads ``states.get(entity_id)`` on the event then
        finds the alert's attributes, which is what a kiosk pop-up wants. An
        entity restored from the registry at boot has nothing parked, so for
        it the call is a no-op.
        """
        await super().async_added_to_hass()
        self.hass.loop.call_soon(
            self.coordinator.async_release_events, self._alert_id, self.entity_id
        )

    @property
    def _alert(self) -> CAPAlert | None:
        alerts = self.coordinator.data or {}
        return alerts.get(self._alert_id)

    @property
    def name(self) -> str | None:
        a = self._alert
        return a.event if a else None

    @property
    def suggested_object_id(self) -> str | None:
        a = self._alert
        uid = self.unique_id
        if not a or not a.event or not uid:
            return None
        return _alert_object_id(uid, a.event)

    @property
    def native_value(self) -> str | None:
        a = self._alert
        return a.severity_normalized if a else None

    @property
    def icon(self) -> str | None:
        a = self._alert
        return a.icon or None if a else None

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        """Sparse CAP attributes, trimmed to what the recorder will store.

        The trim runs here rather than in ``normalize`` so the ``CAPAlert``
        keeps the full text the source sent: ``store.process()`` diffs against
        that, and a platform-induced truncation would otherwise show up in
        ``changed_fields`` as if the feed had reworded the alert.
        """
        a = self._alert
        if not a:
            return {}
        attrs = a.to_attributes()
        attrs["incident_platform_version"] = PLATFORM_VERSION
        # From a provider that places alerts (#316): how far the alert is
        # from the position, 0 when it applies there. Left out when the
        # alert could not be placed, as every unpopulated attribute is.
        distance = (_placement(self.coordinator) or {}).get(a.id)
        if distance is not None:
            attrs["distance_km"] = distance
        return fit_to_budget(attrs)
