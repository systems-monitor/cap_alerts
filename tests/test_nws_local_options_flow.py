"""The options screen for NWS local mode (#316).

Four settings, offered to an NWS entry located by coordinates: whether
coordinates are kept from NWS, the radius, and for a tracker the hysteresis
and whether lock records are remembered. The radius is shown in the
instance's unit of length and stored in kilometres, as every distance in
the code is. Switching local mode on is refused when the zone dataset cannot
be used: the mode never falls back to asking by point, so the entry would
fail every poll.

The flow runs against a real Home Assistant test instance, so the form and
the stored options are the ones Home Assistant produces.
"""

from __future__ import annotations

from typing import Any

import pytest
from homeassistant.data_entry_flow import FlowResultType
from homeassistant.util.unit_system import US_CUSTOMARY_SYSTEM
from pytest_homeassistant_custom_component.common import MockConfigEntry

from custom_components.cap_alerts.flows import nws as nws_flow
from custom_components.cap_alerts.providers import nws_zone_data
from custom_components.cap_alerts.providers.nws_zone_data import (
    REASON_MISSING,
    ZoneDataUnavailableError,
    async_get_zone_data,
)
from tests.test_nws_matching import _lattice

DOMAIN = "cap_alerts"
_FIXED = {"provider": "nws", "gps_loc": "40.25,-74.25"}
_TRACKER = {"provider": "nws", "tracker_entity": "device_tracker.someone"}
_LOCAL_FIELDS = {"local_zones", "radius", "hysteresis_pct", "remember_locks"}


@pytest.fixture
def dataset(monkeypatch) -> dict[str, Any]:
    """The dataset file, stood in for. ``there`` says whether it is on disk."""
    state: dict[str, Any] = {"there": True, "reads": 0}
    zones = _lattice(40.0, -75.0, 2, 2, "NY")

    def read(_path):
        state["reads"] += 1
        if not state["there"]:
            raise ZoneDataUnavailableError(REASON_MISSING, "nothing at the path")
        return zones, next(iter(nws_zone_data.KNOWN_ZONE_DATA))

    monkeypatch.setattr(nws_zone_data, "read_verified", read)
    return state


def _entry(hass, data: dict[str, Any], **options: Any) -> MockConfigEntry:
    entry = MockConfigEntry(
        domain=DOMAIN, title="nws", data=dict(data), options=options
    )
    entry.add_to_hass(hass)
    return entry


async def _form(hass, entry: MockConfigEntry) -> dict[str, Any]:
    return await hass.config_entries.options.async_init(entry.entry_id)


def _fields(form: dict[str, Any]) -> dict[str, Any]:
    return {str(key): key for key in form["data_schema"].schema}


async def _save(hass, entry: MockConfigEntry, **entered: Any) -> dict[str, Any]:
    form = await _form(hass, entry)
    return await hass.config_entries.options.async_configure(
        form["flow_id"], user_input=entered
    )


# ---------------------------------------------------------------------------
# Who is asked what
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("data", "offered"),
    [
        (_FIXED, {"local_zones", "radius"}),
        (_TRACKER, _LOCAL_FIELDS),
        ({"provider": "nws", "zone_id": "NYZ072"}, set()),
        ({"provider": "nws", "zone_id": "NYZ072", "gps_loc": "1,2"}, set()),
        ({"provider": "nws"}, set()),
        ({"provider": "eccc", "gps_loc": "45.4,-75.7"}, set()),
    ],
)
async def test_the_fields_are_offered_to_an_nws_entry_located_by_coordinates(
    hass, enable_custom_integrations, data, offered
):
    """An entry by zone already asks by zone. A fixed location does not
    move, so it is not asked about hysteresis or lock records."""
    form = await _form(hass, _entry(hass, data))

    assert set(_fields(form)) & _LOCAL_FIELDS == offered


async def test_the_defaults_are_off_no_radius_50_percent_and_remembering(
    hass, enable_custom_integrations
):
    fields = _fields(await _form(hass, _entry(hass, _TRACKER)))

    assert fields["local_zones"].default() is False
    assert fields["radius"].default() == 0.0  # the alerts point= would return
    assert fields["hysteresis_pct"].default() == 50.0
    assert fields["remember_locks"].default() is True


# ---------------------------------------------------------------------------
# The radius, in the instance's unit
# ---------------------------------------------------------------------------


async def test_a_metric_instance_enters_and_stores_kilometres(
    hass, enable_custom_integrations
):
    entry = _entry(hass, _FIXED)
    form = await _form(hass, entry)
    assert (
        form["data_schema"]
        .schema[_fields(form)["radius"]]
        .config["unit_of_measurement"]
        == "km"
    )

    result = await _save(hass, entry, radius=250)

    assert result["type"] is FlowResultType.CREATE_ENTRY
    assert entry.options["radius_km"] == 250.0
    assert "radius" not in entry.options  # the form's field is not a setting


async def test_an_instance_in_miles_enters_miles_and_stores_kilometres(
    hass, enable_custom_integrations
):
    """Every distance in the code is in kilometres. 100 miles is stored as
    160.934 km, and is shown as 100 miles when the form is opened again."""
    hass.config.units = US_CUSTOMARY_SYSTEM
    entry = _entry(hass, _FIXED)
    form = await _form(hass, entry)
    fields = _fields(form)
    assert (
        form["data_schema"].schema[fields["radius"]].config["unit_of_measurement"]
        == "mi"
    )
    assert fields["radius"].default() == 0.0  # the default, in any unit

    await _save(hass, entry, radius=100)

    assert entry.options["radius_km"] == 160.934
    assert _fields(await _form(hass, entry))["radius"].default() == 100.0


async def test_there_is_no_upper_limit_and_zero_is_a_radius(
    hass, enable_custom_integrations
):
    entry = _entry(hass, _FIXED)

    await _save(hass, entry, radius=1_000_000)
    assert entry.options["radius_km"] == 1_000_000.0
    await _save(hass, entry, radius=0)
    assert entry.options["radius_km"] == 0.0


@pytest.mark.parametrize("stored", ["100", None, True, float("inf"), float("nan"), [1]])
async def test_a_stored_radius_that_is_not_a_number_is_shown_as_the_default(
    hass, enable_custom_integrations, stored
):
    """Options edited by hand, or damaged. The form must still open."""
    entry = _entry(hass, _TRACKER, radius_km=stored, hysteresis_pct=stored)

    fields = _fields(await _form(hass, entry))

    assert fields["radius"].default() == 0.0
    assert fields["hysteresis_pct"].default() == 50.0


@pytest.mark.parametrize("radius", [float("inf"), float("nan"), -1.0, "wide", True])
async def test_a_radius_that_is_not_one_is_refused(hass, radius):
    """The form's own check stops most of these; this is the check behind it."""
    entry = MockConfigEntry(domain=DOMAIN, data=dict(_FIXED))

    refused = await nws_flow.async_validate_options(hass, entry, {"radius": radius})

    assert refused == "invalid_radius"


# ---------------------------------------------------------------------------
# Switching local mode on
# ---------------------------------------------------------------------------


async def test_local_mode_is_switched_on_when_the_dataset_can_be_used(
    hass, enable_custom_integrations, dataset
):
    """The file is read as the entry will read it, and let go of again."""
    entry = _entry(hass, _TRACKER)

    result = await _save(
        hass,
        entry,
        local_zones=True,
        radius=160,
        hysteresis_pct=15,
        remember_locks=False,
    )

    assert result["type"] is FlowResultType.CREATE_ENTRY
    assert entry.options["local_zones"] is True
    assert entry.options["radius_km"] == 160.0
    assert entry.options["hysteresis_pct"] == 15
    assert entry.options["remember_locks"] is False
    assert dataset["reads"] == 1
    assert not async_get_zone_data(hass).loaded


async def test_local_mode_is_not_switched_on_without_the_dataset(
    hass, enable_custom_integrations, dataset
):
    """It never falls back to asking by point, so the entry would fail every
    poll. The form comes back with the reason and nothing is stored."""
    dataset["there"] = False
    entry = _entry(hass, _FIXED)

    result = await _save(hass, entry, local_zones=True, radius=100)

    assert result["type"] is FlowResultType.FORM
    assert result["errors"] == {"base": "zone_data_unavailable"}
    assert "local_zones" not in entry.options
    assert not async_get_zone_data(hass).loaded


async def test_the_dataset_is_not_read_while_local_mode_stays_off(
    hass, enable_custom_integrations, dataset
):
    entry = _entry(hass, _FIXED)

    await _save(hass, entry, radius=80)

    assert entry.options["local_zones"] is False
    assert dataset["reads"] == 0


async def test_an_entry_by_zone_is_saved_as_before(hass, enable_custom_integrations):
    entry = _entry(hass, {"provider": "nws", "zone_id": "NYZ072"})

    result = await _save(hass, entry, scan_interval=120)

    assert result["type"] is FlowResultType.CREATE_ENTRY
    assert entry.options["scan_interval"] == 120
    assert not _LOCAL_FIELDS & set(entry.options)
    assert "radius_km" not in entry.options
