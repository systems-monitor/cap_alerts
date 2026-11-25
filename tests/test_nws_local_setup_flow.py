"""Choosing NWS local mode when an entry is created, and reconfiguring one in it (#316).

An entry that is to keep its coordinates from NWS must not send them while
it is being set up either. A fixed location is normally checked by asking
NWS whether it serves the point, which sends the point; a tracker entry
polls by point from the moment it exists. So both creation forms offer the
choice, and when it is taken nothing is asked of NWS: a fixed position is
checked against the zone dataset on this system, and the entry is created
already in local mode. Reconfiguring an entry in local mode checks its new
position the same way.

``asked`` records every time a form would have asked NWS about a position.
"""

from __future__ import annotations

import threading
from typing import Any

import pytest
from pytest_homeassistant_custom_component.common import MockConfigEntry

from custom_components.cap_alerts.flows import nws as nws_flow
from custom_components.cap_alerts.flows.common import ScopedEntryFlowMixin
from custom_components.cap_alerts.providers import nws_zone_data
from custom_components.cap_alerts.providers.nws_zone_data import (
    REASON_MISSING,
    ZoneDataUnavailableError,
    async_get_zone_data,
)
from tests.test_config_flow_reconfigure import _reconfigure
from tests.test_config_flow_setup import _menu, _submit
from tests.test_nws_matching import _lattice

DOMAIN = "cap_alerts"
_INSIDE = "40.25,-74.25"
_SIGN_MISSING = "40.25,74.25"  # the same numbers, in central Asia
_TRACKER = "device_tracker.someone"


@pytest.fixture
def dataset(monkeypatch) -> dict[str, Any]:
    """The dataset: squares over 36 to 44 north, 80 to 68 west."""
    state: dict[str, Any] = {"there": True}
    zones = _lattice(36.0, -80.0, 16, 24, "NY")

    def read(_path):
        if not state["there"]:
            raise ZoneDataUnavailableError(REASON_MISSING, "nothing at the path")
        return zones, next(iter(nws_zone_data.KNOWN_ZONE_DATA))

    monkeypatch.setattr(nws_zone_data, "read_verified", read)
    return state


@pytest.fixture
def asked(monkeypatch) -> list[dict[str, Any]]:
    """Every scope a form would have sent to NWS to be checked."""
    sent: list[dict[str, Any]] = []

    async def check(_flow, data):
        sent.append(dict(data))

    monkeypatch.setattr(ScopedEntryFlowMixin, "_async_validate_scope", check)
    return sent


def _default(result: dict[str, Any], field: str) -> Any:
    key = next(key for key in result["data_schema"].schema if str(key) == field)
    return key.default()


# ---------------------------------------------------------------------------
# Creating a fixed location
# ---------------------------------------------------------------------------


async def test_the_choice_is_offered_and_is_off(hass, enable_custom_integrations):
    for step in ("nws_gps_loc", "nws_gps_tracker"):
        form = await _menu(hass, "nws", step)
        assert _default(form, "local_zones") is False


async def test_a_fixed_location_created_in_local_mode_is_never_sent_to_nws(
    hass, enable_custom_integrations, dataset, asked
):
    form = await _menu(hass, "nws", "nws_gps_loc")

    result = await _submit(hass, form, {"gps_loc": _INSIDE, "local_zones": True})

    assert result["type"] == "create_entry"
    assert result["data"] == {"provider": "nws", "gps_loc": _INSIDE}
    assert result["options"] == {"local_zones": True}
    assert asked == []
    assert not async_get_zone_data(hass).loaded  # read for the check, and let go


async def test_without_the_choice_the_point_is_checked_with_nws_as_before(
    hass, enable_custom_integrations, dataset, asked
):
    form = await _menu(hass, "nws", "nws_gps_loc")

    result = await _submit(hass, form, {"gps_loc": _INSIDE})

    assert result["type"] == "create_entry"
    assert result["options"] == {}
    assert asked == [{"provider": "nws", "gps_loc": _INSIDE}]


async def test_a_position_far_from_every_zone_is_refused_without_asking_nws(
    hass, enable_custom_integrations, dataset, asked
):
    """A longitude typed without its sign. NWS would answer that it does not
    serve the point; the dataset gives the same answer here."""
    form = await _menu(hass, "nws", "nws_gps_loc")

    result = await _submit(hass, form, {"gps_loc": _SIGN_MISSING, "local_zones": True})

    assert result["type"] == "form"
    assert result["errors"] == {"base": "point_not_served"}
    assert asked == []


async def test_after_an_error_the_box_stays_ticked_and_nothing_is_sent_on_a_retry(
    hass, enable_custom_integrations, dataset, asked
):
    """The dataset is not there, so the entry cannot be created in local
    mode. The form comes back with the box still ticked and the coordinates
    still in it. Had the box come back unticked, pressing submit again
    would have sent the coordinates."""
    dataset["there"] = False
    form = await _menu(hass, "nws", "nws_gps_loc")

    result = await _submit(hass, form, {"gps_loc": _INSIDE, "local_zones": True})

    assert result["type"] == "form"
    assert result["errors"] == {"base": "zone_data_unavailable"}
    assert _default(result, "local_zones") is True
    assert _default(result, "gps_loc") == _INSIDE
    assert asked == []

    # Submitted again exactly as it was shown, with the file now in place.
    dataset["there"] = True
    again = await _submit(
        hass,
        result,
        {
            "gps_loc": _default(result, "gps_loc"),
            "local_zones": _default(result, "local_zones"),
        },
    )
    assert again["type"] == "create_entry"
    assert again["options"] == {"local_zones": True}
    assert asked == []


async def test_coordinates_that_are_not_coordinates_are_refused_first(
    hass, enable_custom_integrations, dataset, asked
):
    form = await _menu(hass, "nws", "nws_gps_loc")

    result = await _submit(hass, form, {"gps_loc": "north,west", "local_zones": True})

    assert result["errors"] == {"base": "invalid_gps"}
    assert _default(result, "local_zones") is True
    assert asked == []


@pytest.mark.parametrize("gps", ["nonsense", "nan,-74.25", "40.25,inf"])
async def test_the_local_check_refuses_what_it_cannot_read(hass, dataset, gps):
    """The form's own check stops these; this is the check behind it."""
    assert await nws_flow._async_local_position_error(hass, gps, 100.0) == "invalid_gps"
    assert not async_get_zone_data(hass).loaded


async def test_the_local_check_does_not_run_on_the_event_loop(
    hass, dataset, monkeypatch
):
    """It looks through every zone within the radius."""
    where: list[bool] = []
    real = nws_flow.nearby_zones

    def recording(*args: Any) -> Any:
        where.append(threading.current_thread() is threading.main_thread())
        return real(*args)

    monkeypatch.setattr(nws_flow, "nearby_zones", recording)

    assert await nws_flow._async_local_position_error(hass, _INSIDE, 100.0) is None
    assert where == [False]


# ---------------------------------------------------------------------------
# Creating a tracker entry
# ---------------------------------------------------------------------------


async def test_a_tracker_entry_created_in_local_mode_starts_in_it(
    hass, enable_custom_integrations, dataset, asked
):
    """Chosen here and not afterwards in the options, so that the entry's
    first poll does not send the tracker's position."""
    form = await _menu(hass, "nws", "nws_gps_tracker")

    result = await _submit(
        hass, form, {"tracker_entity": _TRACKER, "local_zones": True}
    )

    assert result["type"] == "create_entry"
    assert result["data"] == {"provider": "nws", "tracker_entity": _TRACKER}
    assert result["options"] == {"local_zones": True}
    assert not async_get_zone_data(hass).loaded


async def test_a_tracker_entry_is_not_created_in_local_mode_without_the_dataset(
    hass, enable_custom_integrations, dataset
):
    dataset["there"] = False
    form = await _menu(hass, "nws", "nws_gps_tracker")

    result = await _submit(
        hass, form, {"tracker_entity": _TRACKER, "local_zones": True}
    )

    assert result["type"] == "form"
    assert result["errors"] == {"base": "zone_data_unavailable"}
    assert _default(result, "local_zones") is True
    assert _default(result, "tracker_entity") == _TRACKER


async def test_a_tracker_entry_without_the_choice_is_created_as_before(
    hass, enable_custom_integrations, dataset
):
    dataset["there"] = False  # not needed, and not read
    form = await _menu(hass, "nws", "nws_gps_tracker")

    result = await _submit(hass, form, {"tracker_entity": _TRACKER})

    assert result["type"] == "create_entry"
    assert result["options"] == {}


# ---------------------------------------------------------------------------
# Reconfiguring
# ---------------------------------------------------------------------------


def _entry(hass, **options: Any) -> MockConfigEntry:
    entry = MockConfigEntry(
        domain=DOMAIN,
        title="existing",
        data={"provider": "nws", "gps_loc": "41.75,-72.75"},
        options=options,
    )
    entry.add_to_hass(hass)
    return entry


async def test_an_entry_in_local_mode_does_not_send_its_new_position_either(
    hass, enable_custom_integrations, dataset, asked
):
    entry = _entry(hass, local_zones=True)
    form = await _reconfigure(hass, entry, "reconfigure_nws", "reconfigure_nws_gps_loc")

    result = await _submit(hass, form, {"gps_loc": _INSIDE})

    assert result["type"] == "abort"
    assert entry.data == {"provider": "nws", "gps_loc": _INSIDE}
    assert asked == []


async def test_an_entry_not_in_local_mode_is_checked_with_nws_as_before(
    hass, enable_custom_integrations, dataset, asked
):
    entry = _entry(hass)
    form = await _reconfigure(hass, entry, "reconfigure_nws", "reconfigure_nws_gps_loc")

    await _submit(hass, form, {"gps_loc": _INSIDE})

    assert asked == [{"provider": "nws", "gps_loc": _INSIDE}]


@pytest.mark.parametrize(
    ("options", "accepted"),
    [
        ({"local_zones": True}, False),  # the default 100 km does not reach
        ({"local_zones": True, "radius_km": 100.0}, False),
        ({"local_zones": True, "radius_km": 400.0}, True),
        ({"local_zones": True, "radius_km": 1e9}, True),
        ({"local_zones": True, "radius_km": "wide"}, False),  # read as the default
    ],
)
async def test_the_new_position_is_checked_against_the_entry_s_own_radius(
    hass, enable_custom_integrations, dataset, asked, options, accepted
):
    """A position 250 km east of the last zone can have alerts within 400 km
    and none within 100."""
    entry = _entry(hass, **options)
    form = await _reconfigure(hass, entry, "reconfigure_nws", "reconfigure_nws_gps_loc")

    result = await _submit(hass, form, {"gps_loc": "40.25,-65.0"})

    assert (result["type"] == "abort") is accepted
    if not accepted:
        assert result["errors"] == {"base": "point_not_served"}
    assert asked == []


async def test_reconfiguring_in_local_mode_without_the_dataset_changes_nothing(
    hass, enable_custom_integrations, dataset, asked
):
    dataset["there"] = False
    entry = _entry(hass, local_zones=True)
    form = await _reconfigure(hass, entry, "reconfigure_nws", "reconfigure_nws_gps_loc")

    result = await _submit(hass, form, {"gps_loc": _INSIDE})

    assert result["errors"] == {"base": "zone_data_unavailable"}
    assert entry.data["gps_loc"] == "41.75,-72.75"
    assert asked == []
