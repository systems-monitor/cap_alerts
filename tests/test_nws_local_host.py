"""An NWS entry in local mode inside Home Assistant: set up, restarted, unloaded, removed (#316).

``providers/nws_local.py`` is what connects the three parts built before it:
the provider's local-mode poll (``nws.py``), the shared zone dataset
(``nws_zone_data.py``) and the entry's lock records on disk
(``nws_lock_data.py``). These tests set a real config entry up in a test
instance, with the service and the dataset file stood in for, and hold the
whole to what the parts promise separately:

* nothing is sent by point, at setup or on any poll;
* a restart asks NWS exactly what was asked before it, because the lock
  record was written down and is taken up again;
* without the dataset the entry fails and sends nothing;
* unloading writes the records and lets go of the dataset, and removing the
  entry removes the file.
"""

from __future__ import annotations

import itertools
import json
import random
import threading
from datetime import datetime, timedelta
from types import SimpleNamespace
from typing import Any

import pytest
from homeassistant.config_entries import ConfigEntryDisabler, ConfigEntryState
from homeassistant.core import HomeAssistant
from homeassistant.data_entry_flow import FlowResultType
from homeassistant.helpers import entity_registry as er
from homeassistant.util import dt as dt_util
from pytest_homeassistant_custom_component.common import (
    MockConfigEntry,
    async_fire_time_changed,
)

from custom_components.cap_alerts import diagnostics
from custom_components.cap_alerts.providers import (
    ProviderError,
    nws_offset,
    nws_zone_data,
)
from custom_components.cap_alerts.providers.nws import NWSProvider
from custom_components.cap_alerts.providers.nws_local import NWSLocalHost, local_mode
from custom_components.cap_alerts.providers.nws_lock_data import (
    LOCK_SAVE_DELAY,
    LockRecordFile,
)
from custom_components.cap_alerts.providers.nws_offset import LockStore
from custom_components.cap_alerts.providers.nws_zone_data import (
    REASON_MISSING,
    ZoneDataUnavailableError,
    async_get_zone_data,
    zone_data_path,
)
from custom_components.cap_alerts.providers.nws_zones import ZoneSet
from tests.test_nws_local import (
    _HOME,
    _NWS,
    _alert,
    _everywhere,
    _number,
    _statement,
)
from tests.test_nws_lock_data import real_storage
from tests.test_nws_matching import _lattice

DOMAIN = "cap_alerts"
_DATA = {"provider": "nws", "gps_loc": "40.25,-74.25"}
_OPTIONS = {"local_zones": True, "radius_km": 100.0}


@pytest.fixture(scope="module")
def lattice() -> ZoneSet:
    return _lattice(36.0, -80.0, 16, 24, "NY")


@pytest.fixture
def storage(hass, tmp_path, enable_custom_integrations):
    with real_storage(hass, tmp_path) as directory:
        yield directory


@pytest.fixture
def dataset(lattice, monkeypatch) -> dict[str, Any]:
    """The dataset file, stood in for. ``there`` says whether it is on disk."""
    state: dict[str, Any] = {"there": True, "reads": 0}

    def read(_path):
        state["reads"] += 1
        if not state["there"]:
            raise ZoneDataUnavailableError(REASON_MISSING, "nothing at the path")
        return lattice, next(iter(nws_zone_data.KNOWN_ZONE_DATA))

    monkeypatch.setattr(nws_zone_data, "read_verified", read)
    return state


@pytest.fixture
def service(monkeypatch) -> _NWS:
    """The NWS service, for every provider the instance makes."""
    stand_in = _NWS(_everywhere())

    async def page(_provider, session, url, *, user_agent=None):
        return await stand_in(session, url, user_agent=user_agent)

    monkeypatch.setattr(NWSProvider, "_fetch_page", page)
    return stand_in


def _entry(hass: HomeAssistant, **options: Any) -> MockConfigEntry:
    entry = MockConfigEntry(
        domain=DOMAIN,
        data=dict(_DATA),
        options={**_OPTIONS, **options},
        unique_id="nws-local-test",
    )
    entry.add_to_hass(hass)
    return entry


async def _set_up(hass: HomeAssistant, entry: MockConfigEntry) -> None:
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()


def _lock_file(storage, entry: MockConfigEntry):
    return storage / f"cap_alerts.{entry.entry_id}.nws_locks"


async def _after_the_save_delay(hass: HomeAssistant) -> None:
    async_fire_time_changed(
        hass, dt_util.utcnow() + timedelta(seconds=LOCK_SAVE_DELAY + 1)
    )
    await hass.async_block_till_done()


# ---------------------------------------------------------------------------
# Which entries run in local mode
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("data", "options", "expected"),
    [
        ({"provider": "nws", "gps_loc": "1,2"}, {"local_zones": True}, (True, True)),
        (
            {"provider": "nws", "tracker_entity": "device_tracker.x"},
            {"local_zones": True, "remember_locks": False},
            (True, False),
        ),
        ({"provider": "nws", "gps_loc": "1,2"}, {}, (False, True)),
        ({"provider": "nws", "gps_loc": "1,2"}, {"local_zones": False}, (False, True)),
        (
            {"provider": "nws", "zone_id": "NYZ072"},
            {"local_zones": True},
            (False, True),
        ),
        (
            {"provider": "nws", "zone_id": "NYZ072", "gps_loc": "1,2"},
            {"local_zones": True},
            (False, True),
        ),
        ({"provider": "eccc", "gps_loc": "1,2"}, {"local_zones": True}, (False, True)),
        ({"provider": "nws"}, {"local_zones": True}, (False, True)),
    ],
)
def test_local_mode_is_for_an_nws_entry_located_by_coordinates(data, options, expected):
    assert local_mode(data, options) == expected


# ---------------------------------------------------------------------------
# A whole entry
# ---------------------------------------------------------------------------


async def test_an_entry_in_local_mode_sets_up_and_never_asks_by_point(
    hass, storage, dataset, service
):
    """Set up from nothing: the dataset is read once, on the first poll and
    not before; every request is by zone list; the alert at the position is
    there; and the lock record made is on disk after the save delay."""
    entry = _entry(hass)
    assert dataset["reads"] == 0

    await _set_up(hass, entry)

    assert entry.state is ConfigEntryState.LOADED
    assert dataset["reads"] == 1
    assert service.urls
    for url in service.urls:
        assert "zone=" in url
        assert "point" not in url
        assert "40.25" not in url
    here = f"{_number(*_HOME):04d}"
    assert any(
        alert.parameters["VTEC"][0].split(".")[5] == here
        for alert in entry.runtime_data.data.values()
    )

    await _after_the_save_delay(hass)
    document = json.loads(_lock_file(storage, entry).read_text())
    assert len(document["data"]["records"]) == 1
    assert document["data"]["current"] == 0


async def test_a_restart_asks_what_was_asked_before_it(
    hass, storage, dataset, service, monkeypatch
):
    """The point of keeping the records. Unloaded and set up again, the
    entry takes up the record it made and names the same zones. With the
    file gone the place is drawn again, with another offset: that is what
    a restart would cost without the file.

    The draws are made from known seeds here. Two draws left to chance name
    the same zones on this coarse lattice about once in 150 times, and a
    test must not depend on that.
    """
    seeds = itertools.count(1)
    monkeypatch.setattr(
        nws_offset,
        "secrets",
        SimpleNamespace(SystemRandom=lambda: random.Random(next(seeds))),
    )

    def record() -> list[float]:
        document = json.loads(_lock_file(storage, entry).read_text())
        assert len(document["data"]["records"]) == 1
        return document["data"]["records"][0]

    entry = _entry(hass)
    await _set_up(hass, entry)
    first = service.shape()[0]

    assert await hass.config_entries.async_unload(entry.entry_id)
    await hass.async_block_till_done()
    drawn = record()  # written at unload, no delay
    service.urls.clear()
    await _set_up(hass, entry)

    assert service.shape()[0] == first
    assert record() == drawn

    assert await hass.config_entries.async_unload(entry.entry_id)
    await hass.async_block_till_done()
    _lock_file(storage, entry).unlink()
    await _set_up(hass, entry)
    assert await hass.config_entries.async_unload(entry.entry_id)
    await hass.async_block_till_done()

    again = record()
    assert again[:2] == drawn[:2]  # the same place
    assert again[3:5] != drawn[3:5]  # through another offset and bearing


async def test_without_the_dataset_the_entry_is_not_ready_and_nothing_is_sent(
    hass, storage, dataset, service
):
    """It never falls back to asking by point. The reason is kept for
    diagnostics and names no position."""
    dataset["there"] = False
    entry = _entry(hass)

    assert not await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()

    assert entry.state is ConfigEntryState.SETUP_RETRY
    assert service.urls == []
    assert not async_get_zone_data(hass).loaded

    # The file is put in place; the next attempt finds it.
    dataset["there"] = True
    await hass.config_entries.async_reload(entry.entry_id)
    await hass.async_block_till_done()
    assert entry.state is ConfigEntryState.LOADED
    assert service.urls


async def test_an_entry_started_out_of_coverage_loads_with_no_alerts(
    hass, storage, dataset, service
):
    """Home Assistant restarted while the tracker is abroad. By point the
    entry would wait in setup retry until the tracker came back."""
    entry = MockConfigEntry(
        domain=DOMAIN,
        data={"provider": "nws", "gps_loc": "10.0,-30.0"},
        options=dict(_OPTIONS),
        unique_id="nws-local-abroad",
    )
    entry.add_to_hass(hass)

    await _set_up(hass, entry)

    assert entry.state is ConfigEntryState.LOADED
    assert not entry.runtime_data.data
    assert service.urls == []


async def test_unloading_lets_go_of_the_dataset_and_removing_removes_the_file(
    hass, storage, dataset, service
):
    entry = _entry(hass)
    await _set_up(hass, entry)
    assert async_get_zone_data(hass).loaded

    assert await hass.config_entries.async_unload(entry.entry_id)
    await hass.async_block_till_done()

    assert not async_get_zone_data(hass).loaded
    assert _lock_file(storage, entry).exists()

    await hass.config_entries.async_remove(entry.entry_id)
    await hass.async_block_till_done()

    assert not _lock_file(storage, entry).exists()
    assert entry.entry_id not in hass.data[DOMAIN]["nws_local"]
    # No write scheduled before the removal brings the file back after it.
    await _after_the_save_delay(hass)
    assert not _lock_file(storage, entry).exists()


async def test_two_entries_share_one_dataset_and_keep_separate_records(
    hass, storage, dataset, service
):
    first = _entry(hass)
    second = MockConfigEntry(
        domain=DOMAIN,
        data={"provider": "nws", "gps_loc": "41.75,-72.75"},
        options=dict(_OPTIONS),
        unique_id="nws-local-test-2",
    )
    second.add_to_hass(hass)

    await _set_up(hass, first)  # setting the integration up loads both
    assert second.state is ConfigEntryState.LOADED
    await _after_the_save_delay(hass)

    assert dataset["reads"] == 1
    records = [
        json.loads(_lock_file(storage, entry).read_text())["data"]["records"]
        for entry in (first, second)
    ]
    assert len(records[0]) == len(records[1]) == 1
    assert records[0][0][:2] != records[1][0][:2]

    assert await hass.config_entries.async_unload(first.entry_id)
    await hass.async_block_till_done()
    assert async_get_zone_data(hass).loaded  # the second entry still holds it
    assert await hass.config_entries.async_unload(second.entry_id)
    await hass.async_block_till_done()
    assert not async_get_zone_data(hass).loaded


async def test_with_the_option_off_nothing_of_local_mode_is_touched(
    hass, storage, dataset, monkeypatch
):
    """An entry that asks by point reads no dataset and writes no lock
    records, and its provider is given nothing."""
    asked: list[str] = []

    async def page(_provider, _session, url, *, user_agent=None):
        asked.append(url)
        return {"type": "FeatureCollection", "features": []}

    monkeypatch.setattr(NWSProvider, "_fetch_page", page)
    entry = _entry(hass, local_zones=False)

    await _set_up(hass, entry)
    await _after_the_save_delay(hass)

    assert asked and all("point=40.25,-74.25" in url for url in asked)
    assert dataset["reads"] == 0
    assert entry.runtime_data.provider.local is None
    assert not _lock_file(storage, entry).exists()


async def test_with_remembering_off_the_entry_keeps_only_the_record_in_force(
    hass, storage, dataset, service
):
    """The entry's setting reaches its file: three records were kept, the
    setting is switched off, and the next setup leaves the one in force."""
    entry = _entry(hass, remember_locks=False)
    locks = LockStore()
    for place in ((36.5, -79.0), (43.0, -70.0), _HOME):
        locks.lock_for(*place, radius_km=100.0, hysteresis_pct=0.0, today=1)
    await LockRecordFile(hass, entry.entry_id).async_save_now(locks)
    kept = json.loads(_lock_file(storage, entry).read_text())["data"]["records"]
    assert len(kept) == 3

    await _set_up(hass, entry)
    await _after_the_save_delay(hass)

    after = json.loads(_lock_file(storage, entry).read_text())["data"]["records"]
    assert [record[:6] for record in after] == [kept[2][:6]]


async def test_switching_the_option_on_in_the_form_stops_the_requests_by_point(
    hass, storage, dataset, monkeypatch
):
    """The whole path a user takes: an entry that asks by point, the options
    form, the option switched on, the reload that follows, and from then on
    requests by zone list only."""
    asked: list[str] = []

    async def page(_provider, _session, url, *, user_agent=None):
        asked.append(url)
        return {"type": "FeatureCollection", "features": []}

    monkeypatch.setattr(NWSProvider, "_fetch_page", page)
    entry = _entry(hass, local_zones=False)
    await _set_up(hass, entry)
    assert asked and all("point=40.25,-74.25" in url for url in asked)

    asked.clear()
    form = await hass.config_entries.options.async_init(entry.entry_id)
    result = await hass.config_entries.options.async_configure(
        form["flow_id"], user_input={"local_zones": True, "radius": 100}
    )
    await hass.async_block_till_done()

    assert result["type"] is FlowResultType.CREATE_ENTRY
    assert entry.state is ConfigEntryState.LOADED
    assert entry.runtime_data.provider.local is not None
    assert asked
    for url in asked:
        assert "zone=" in url
        assert "point" not in url
        assert "40.25" not in url


async def test_a_damaged_lock_file_does_not_stop_the_entry(
    hass, storage, dataset, service, caplog
):
    """The records that can be read are used, the file is made whole, and
    the entry sets up."""
    entry = _entry(hass)
    await _set_up(hass, entry)
    first = service.shape()[0]
    assert await hass.config_entries.async_unload(entry.entry_id)
    await hass.async_block_till_done()
    file = _lock_file(storage, entry)
    whole = file.read_bytes()
    file.write_bytes(whole[: whole.rindex(b"]") - 1] + b"\xff\x00 and then nothing")

    service.urls.clear()
    await _set_up(hass, entry)

    assert entry.state is ConfigEntryState.LOADED
    assert service.shape()[0] == first  # the record survived the damage
    assert "1 record(s) recovered" in caplog.text
    assert len(json.loads(file.read_text())["data"]["records"]) == 1


# ---------------------------------------------------------------------------
# The zone data file goes with the last entry that uses it
# ---------------------------------------------------------------------------


def _zone_file(hass: HomeAssistant, storage):
    """A file at the dataset's fixed path. Reading it is stood in for by the
    ``dataset`` fixture, so what it holds does not matter here."""
    path = zone_data_path(hass)
    assert path.parent == storage
    path.write_bytes(b"the zone data")
    return path


_BY_ZONE = {"provider": "nws", "zone_id": "NYZ005"}


def _other_entry(
    hass: HomeAssistant,
    unique_id: str,
    data: dict[str, Any] | None = None,
    **options: Any,
) -> MockConfigEntry:
    entry = MockConfigEntry(
        domain=DOMAIN, data=dict(data or _DATA), options=options, unique_id=unique_id
    )
    entry.add_to_hass(hass)
    return entry


async def _set_up_all(hass: HomeAssistant, *entries: MockConfigEntry) -> None:
    """Setting up one entry of an integration sets up the rest with it."""
    assert await hass.config_entries.async_setup(entries[0].entry_id)
    await hass.async_block_till_done()
    assert all(entry.state is ConfigEntryState.LOADED for entry in entries)


async def _remove(hass: HomeAssistant, entry: MockConfigEntry) -> None:
    await hass.config_entries.async_remove(entry.entry_id)
    await hass.async_block_till_done()


async def test_the_zone_data_goes_with_the_last_local_mode_entry(
    hass, storage, dataset, service
):
    file = _zone_file(hass, storage)
    first = _entry(hass)
    second = _other_entry(hass, "nws-local-second", **_OPTIONS)
    by_zone = _other_entry(hass, "nws-by-zone", _BY_ZONE)
    await _set_up_all(hass, first, second, by_zone)

    await _remove(hass, first)
    assert file.exists()  # the second still uses it

    await _remove(hass, second)
    assert not file.exists()
    # The entry configured by zone is untouched.
    assert by_zone.state is ConfigEntryState.LOADED


async def test_an_entry_that_never_used_it_does_not_take_the_zone_data_with_it(
    hass, storage, dataset, service
):
    """The file was put there ahead of turning local mode on. Deleting some
    other entry leaves it, while any entry remains."""
    file = _zone_file(hass, storage)
    by_zone = _other_entry(hass, "nws-by-zone", _BY_ZONE)
    another = _other_entry(hass, "nws-by-zone-too", {**_BY_ZONE, "zone_id": "NYZ006"})
    await _set_up_all(hass, by_zone, another)

    await _remove(hass, by_zone)

    assert file.exists()


async def test_the_zone_data_goes_with_the_integration_s_last_entry(
    hass, storage, dataset, service
):
    """Whatever that entry was: nothing is left behind when the integration is."""
    file = _zone_file(hass, storage)
    by_zone = _other_entry(hass, "nws-by-zone", _BY_ZONE)
    await _set_up_all(hass, by_zone)

    await _remove(hass, by_zone)

    assert not file.exists()


async def test_a_disabled_local_mode_entry_keeps_the_zone_data(
    hass, storage, dataset, service
):
    """It needs the file when it is enabled again."""
    file = _zone_file(hass, storage)
    first = _entry(hass)
    disabled = MockConfigEntry(
        domain=DOMAIN,
        data=dict(_DATA),
        options=dict(_OPTIONS),
        unique_id="nws-local-disabled",
        disabled_by=ConfigEntryDisabler.USER,
    )
    disabled.add_to_hass(hass)
    await _set_up(hass, first)

    await _remove(hass, first)

    assert file.exists()


async def test_turning_local_mode_off_keeps_the_zone_data(
    hass, storage, dataset, service
):
    """It may be turned on again. Only deleting the entry removes the file."""
    file = _zone_file(hass, storage)
    entry = _entry(hass)
    await _set_up(hass, entry)

    hass.config_entries.async_update_entry(entry, options={"local_zones": False})
    await hass.async_block_till_done()
    assert file.exists()

    await _remove(hass, entry)
    assert not file.exists()  # the integration's last entry


async def test_an_entry_is_removed_even_if_the_zone_data_cannot_be(
    hass, storage, dataset, service, caplog
):
    path = zone_data_path(hass)
    path.mkdir()
    entry = _entry(hass)
    await _set_up(hass, entry)

    await _remove(hass, entry)

    assert hass.config_entries.async_get_entry(entry.entry_id) is None
    assert path.is_dir()
    assert "could not be removed" in caplog.text
    assert not _lock_file(storage, entry).exists()


# ---------------------------------------------------------------------------
# The entities: three counts, and a distance on each alert
# ---------------------------------------------------------------------------


def _leaves(payload: Any) -> tuple[list[float], str]:
    """Every number in a diagnostics payload, and every key and string in
    it but the timestamps, as one text."""
    numbers: list[float] = []
    words: list[str] = []

    def walk(value: Any) -> None:
        if isinstance(value, dict):
            for key, inner in value.items():
                words.append(str(key))
                walk(inner)
        elif isinstance(value, (list, tuple)):
            for inner in value:
                walk(inner)
        elif isinstance(value, bool) or value is None:
            return
        elif isinstance(value, (int, float)):
            numbers.append(float(value))
        else:
            try:
                datetime.fromisoformat(str(value))
            except ValueError:
                words.append(str(value))

    walk(payload)
    return numbers, "\n".join(words)


def _count(hass: HomeAssistant, entry: MockConfigEntry, suffix: str):
    """The state of one of the entry's count sensors, or ``None`` if there is none."""
    entity_id = er.async_get(hass).async_get_entity_id(
        "sensor", DOMAIN, f"{entry.entry_id}_{suffix}"
    )
    return None if entity_id is None else hass.states.get(entity_id)


async def test_an_entry_in_local_mode_counts_at_the_position_nearby_and_both(
    hass, storage, dataset, service
):
    """The count that existed before keeps its meaning: alerts that apply at
    the position. Beside it are the alerts within the radius that do not,
    and the two together. Each alert's sensor carries its distance."""
    entry = _entry(hass)

    await _set_up(hass, entry)

    here, nearby, both = (
        _count(hass, entry, suffix)
        for suffix in ("count", "count_nearby", "count_area")
    )
    assert here.state == "1"  # the square the position is in
    assert int(nearby.state) > 5
    assert int(both.state) == 1 + int(nearby.state) == len(entry.runtime_data.data)
    for state in (here, nearby, both):
        assert state.attributes["active"] == int(state.state)
        assert state.attributes["upcoming"] == 0

    distances = [
        state.attributes["distance_km"]
        for state in hass.states.async_all("sensor")
        if "distance_km" in state.attributes
    ]
    assert len(distances) == int(both.state)
    assert distances.count(0.0) == 1
    assert all(0.0 <= distance <= 102.0 for distance in distances)


async def test_until_the_first_poll_the_counts_by_place_are_unknown(
    hass, storage, dataset, service
):
    """Alerts restored at startup have not been placed. Counting every one
    as at the position would raise that count, for an alert two counties
    away, on every restart. The count of everything held is known."""
    entry = _entry(hass)
    await _set_up(hass, entry)
    held = len(entry.runtime_data.data)
    entry.runtime_data.provider.placement = None  # as before the first poll
    entry.runtime_data.async_update_listeners()
    await hass.async_block_till_done()

    assert _count(hass, entry, "count").state == "unknown"
    assert _count(hass, entry, "count_nearby").state == "unknown"
    assert _count(hass, entry, "count_area").state == str(held)
    assert "active" not in _count(hass, entry, "count").attributes


async def test_an_alert_that_cannot_be_placed_counts_at_the_position(
    hass, storage, dataset, service
):
    """It may be for the position. Counted as nearby, a count of zero at the
    position would say that nothing is."""
    here = _number(*_HOME)
    newer = _alert(3, [here])
    newer["properties"]["affectedZones"] = [
        "https://api.weather.gov/zones/forecast/NYZ999"
    ]
    service.active = [newer]
    entry = _entry(hass)

    await _set_up(hass, entry)

    assert _count(hass, entry, "count").state == "1"
    assert _count(hass, entry, "count_nearby").state == "0"
    # Attributes are sparse: an alert that was not placed carries no distance.
    (state,) = (
        state
        for state in hass.states.async_all("sensor")
        if state.attributes.get("device_class") == "incident"
    )
    assert "distance_km" not in state.attributes


async def test_a_product_without_vtec_is_counted_where_it_is(
    hass, storage, dataset, service
):
    """A Special Weather Statement for the square the position is in and one
    for a square to the east. The provider gives such products IDs of its
    own; each is still counted where it lies."""
    here = _number(*_HOME)
    service.active = [_statement(1, [here]), _statement(2, [here + 2])]
    entry = _entry(hass)

    await _set_up(hass, entry)

    assert _count(hass, entry, "count").state == "1"
    assert _count(hass, entry, "count_nearby").state == "1"
    assert _count(hass, entry, "count_area").state == "2"
    distances = sorted(
        state.attributes["distance_km"]
        for state in hass.states.async_all("sensor")
        if "distance_km" in state.attributes
    )
    assert distances[0] == 0.0
    # Two squares east: its near edge is three quarters of a degree away.
    assert distances[1] == pytest.approx(63.7, abs=0.5)


async def test_the_diagnostics_download_holds_nothing_a_place_could_be_worked_out_from(
    hass, storage, dataset, service
):
    """The download is pasted into public issues. For a local-mode entry it
    says what the mode did, in counts. It carries no coordinate, no number
    of the lock record, no distance, and no zone outside the alert rows,
    which list what NWS published for the area."""
    entry = _entry(hass)
    await _set_up(hass, entry)
    provider = entry.runtime_data.provider

    payload = await diagnostics.async_get_config_entry_diagnostics(hass, entry)

    local = payload["source"]["local_mode"]
    assert local["position"] == "in_coverage"
    assert local["zone_lists"] == len(service.asked()) > 0
    assert local["lock_records"] == 1
    assert sum(local["alerts_placed"].values()) == len(entry.runtime_data.data)
    assert local["alerts_placed"]["at_position"] == 1
    assert local["zone_dataset"] == {
        "loaded": True,
        "sha256": next(iter(nws_zone_data.KNOWN_ZONE_DATA)),
        "release_date": next(iter(nws_zone_data.KNOWN_ZONE_DATA.values())),
    }
    assert all(
        url.endswith("zone=**REDACTED**") for url in payload["source"]["endpoints"]
    )

    # Timestamps are set aside first: the seconds of one can read like the
    # start of a coordinate, and this test must not depend on the clock.
    numbers, text = _leaves(payload)
    secret = [*_HOME, *provider.local.locks.as_dict()["records"][0]]
    secret = [abs(value) for value in secret if value != int(value)]
    assert len(secret) >= 2  # the position, and what the offset was drawn as
    # A whole number in the download is a setting. Anything else is compared.
    measured = [abs(n) for n in numbers if n != int(n)]
    assert not [n for n in measured if any(abs(n - s) < 1e-3 for s in secret)]
    for value in secret:
        assert f"{value:.2f}" not in text and f"{value:.4f}" not in text
    assert "point=" not in text and "distance" not in text
    # Zone codes appear in the alert rows and nowhere else.
    rows = payload["alerts"].pop("entries")
    assert any("NYZ" in json.dumps(row) for row in rows)
    assert "NYZ" not in json.dumps(payload)


async def test_an_entry_that_asks_by_point_has_one_count_and_no_distances(
    hass, storage, dataset, monkeypatch
):
    here = _number(*_HOME)

    async def page(_provider, _session, _url, *, user_agent=None):
        found = [_alert(1, [here]), _alert(2, [here])]
        return {"type": "FeatureCollection", "features": found}

    monkeypatch.setattr(NWSProvider, "_fetch_page", page)
    entry = _entry(hass, local_zones=False)

    await _set_up(hass, entry)

    assert _count(hass, entry, "count").state == "2"
    assert _count(hass, entry, "count_nearby") is None
    assert _count(hass, entry, "count_area") is None
    assert not any(
        "distance_km" in state.attributes for state in hass.states.async_all("sensor")
    )


async def test_switching_local_mode_off_takes_the_two_extra_counts_away(
    hass, storage, dataset, service, monkeypatch
):
    """They would otherwise stay in the registry for ever, unavailable."""
    entry = _entry(hass)
    await _set_up(hass, entry)
    registry = er.async_get(hass)
    extra = [f"{entry.entry_id}_count_nearby", f"{entry.entry_id}_count_area"]
    assert all(registry.async_get_entity_id("sensor", DOMAIN, uid) for uid in extra)

    async def page(_provider, _session, _url, *, user_agent=None):
        return {"type": "FeatureCollection", "features": []}

    monkeypatch.setattr(NWSProvider, "_fetch_page", page)
    hass.config_entries.async_update_entry(
        entry, options={**entry.options, "local_zones": False}
    )
    await hass.async_block_till_done()

    assert entry.state is ConfigEntryState.LOADED
    assert not any(registry.async_get_entity_id("sensor", DOMAIN, uid) for uid in extra)
    assert _count(hass, entry, "count") is not None


# ---------------------------------------------------------------------------
# The host by itself
# ---------------------------------------------------------------------------


async def test_a_poll_still_running_at_unload_cannot_take_the_dataset_up_again(
    hass, storage, dataset
):
    """Nothing would let go of it afterwards."""
    provider = NWSProvider()
    host = NWSLocalHost(hass, "entry-x")
    await host.async_attach(provider)
    local = provider.local
    assert local is not None
    assert len(await local.zones()) == 768

    await host.async_detach()

    assert provider.local is None
    assert not async_get_zone_data(hass).loaded
    with pytest.raises(ProviderError, match="being unloaded"):
        await local.zones()
    assert not async_get_zone_data(hass).loaded


async def test_an_unload_while_the_dataset_is_being_read_does_not_leave_it_held(
    hass, storage, dataset, lattice, monkeypatch
):
    """The first poll is reading the file when the entry is unloaded. The
    read finishes afterwards; what it read must be let go of, and the poll
    must fail."""
    reading, finish = threading.Event(), threading.Event()

    def slow(_path):
        reading.set()
        assert finish.wait(10)
        return lattice, next(iter(nws_zone_data.KNOWN_ZONE_DATA))

    monkeypatch.setattr(nws_zone_data, "read_verified", slow)
    provider = NWSProvider()
    host = NWSLocalHost(hass, "entry-x")
    await host.async_attach(provider)
    assert provider.local is not None
    poll = hass.async_create_task(provider.local.zones())
    assert await hass.async_add_executor_job(reading.wait, 10)

    await host.async_detach()
    finish.set()

    with pytest.raises(ProviderError, match="being unloaded"):
        await poll
    assert not async_get_zone_data(hass).loaded


async def test_a_dataset_that_cannot_be_used_is_the_provider_s_own_kind_of_failure(
    hass, storage, dataset
):
    dataset["there"] = False
    provider = NWSProvider()
    await NWSLocalHost(hass, "entry-x").async_attach(provider)
    assert provider.local is not None

    with pytest.raises(ProviderError, match="NWS zone data missing"):
        await provider.local.zones()


async def test_the_lock_record_setting_reaches_the_records(hass, storage, dataset):
    remembering, forgetting = NWSProvider(), NWSProvider()
    await NWSLocalHost(hass, "a").async_attach(remembering)
    await NWSLocalHost(hass, "b", remember=False).async_attach(forgetting)

    for provider in (remembering, forgetting):
        assert provider.local is not None
        for step in range(3):
            provider.local.locks.lock_for(
                36.0 + 2.0 * step,
                -75.0,
                radius_km=100.0,
                hysteresis_pct=50.0,
                today=1,
            )

    assert remembering.local is not None and forgetting.local is not None
    assert len(remembering.local.locks) == 3
    assert len(forgetting.local.locks) == 1


async def test_a_record_made_by_a_poll_that_then_fails_is_still_written(
    hass, storage, dataset, monkeypatch
):
    """The record is made before anything is asked. If the request then
    fails, the next poll must find the same record and not draw another."""
    provider = NWSProvider()
    host = NWSLocalHost(hass, "entry-x")
    await host.async_attach(provider)

    async def down(_session, _url, *, user_agent=None):
        raise ProviderError("NWS API returned 503")

    monkeypatch.setattr(provider, "_fetch_page", down)
    with pytest.raises(ProviderError):
        await provider.async_fetch(
            None, {"tracker_entity": "t", "gps_loc": "40.25,-74.25"}, _OPTIONS
        )
    await _after_the_save_delay(hass)

    file = storage / "cap_alerts.entry-x.nws_locks"
    assert len(json.loads(file.read_text())["data"]["records"]) == 1
    await host.async_detach()


def test_the_alert_helper_is_the_one_the_provider_tests_use():
    """These tests lean on the provider tests' stand-ins; this keeps the
    lean visible if they change."""
    assert _alert(1, [0])["properties"]["geocode"]["UGC"] == ["NYZ000"]
