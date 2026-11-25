"""How the NWS provider reads a reply: record by record, page by page, to a size.

A reply is many alerts. One record that cannot be read is set aside and the
rest are returned; the pages of a reply come from the service's own host; and
a reply is read only up to a ceiling. These hold for every NWS entry, by
zone, by point and in local mode.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from homeassistant.helpers.aiohttp_client import async_get_clientsession

from custom_components.cap_alerts.providers import ProviderError
from custom_components.cap_alerts.providers import nws as nws_mod
from custom_components.cap_alerts.providers.nws import NWSProvider

_ZONE = {"zone_id": "NYZ072"}
_ACTIVE = f"{nws_mod.NWS_API_BASE}?zone=NYZ072"
_GEOJSON = {"Content-Type": "application/geo+json"}


def _record(
    number: int, *, action: str = "NEW", msg_type: str = "Alert"
) -> dict[str, Any]:
    return {
        "geometry": None,
        "properties": {
            "id": f"https://api.weather.gov/alerts/urn:oid:{number:04d}.{action}",
            "event": "Severe Thunderstorm Warning",
            "messageType": msg_type,
            "status": "Actual",
            "severity": "Severe",
            "expires": "2099-01-01T00:00:00+00:00",
            "affectedZones": ["https://api.weather.gov/zones/forecast/NYZ072"],
            "geocode": {"UGC": ["NYZ072"]},
            "parameters": {
                "VTEC": [
                    f"/O.{action}.KOKX.SV.W.{number:04d}.260414T1947Z-260414T2045Z/"
                ]
            },
        },
    }


def _reply(features: Any, **extra: Any) -> dict[str, Any]:
    return {"type": "FeatureCollection", "features": features, **extra}


def _damaged(how: str) -> Any:
    record = _record(99)
    props = record["properties"]
    if how == "not a record":
        return "an alert"
    if how == "nothing":
        return None
    if how == "a list":
        return [1, 2, 3]
    if how == "no properties":
        return {"geometry": None}
    if how == "properties are text":
        return {"properties": "x"}
    if how == "no address of its own":
        del props["id"]
    elif how == "no event":
        props["event"] = "   "
    elif how == "a list for its headline":
        props["headline"] = ["two", "headlines"]
    elif how == "a number for its sender":
        props["senderName"] = 7
    elif how == "geocode is text":
        props["geocode"] = "NYZ072"
    elif how == "parameters are a list":
        props["parameters"] = ["VTEC"]
    elif how == "zones are a number":
        props["affectedZones"] = 12
    return record


_DAMAGE = [
    "not a record",
    "nothing",
    "a list",
    "no properties",
    "properties are text",
    "no address of its own",
    "no event",
    "a list for its headline",
    "a number for its sender",
    "geocode is text",
    "parameters are a list",
    "zones are a number",
]


async def _poll(hass, provider: NWSProvider, config: dict[str, Any] = _ZONE):
    return await provider.async_fetch(async_get_clientsession(hass), config, {})


# ---------------------------------------------------------------------------
# Record by record
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("how", _DAMAGE)
async def test_a_record_that_cannot_be_read_does_not_cost_the_others(
    hass, aioclient_mock, caplog, how
):
    """The alerts around it are returned, in their order, and the entry
    stays available. It used to be that such a record failed the poll."""
    features = [_record(1), _damaged(how), _record(2)]
    aioclient_mock.get(_ACTIVE, json=_reply(features), headers=_GEOJSON)

    alerts = await _poll(hass, NWSProvider())

    assert [alert.identifier[-8:] for alert in alerts] == ["0001.NEW", "0002.NEW"]
    assert caplog.text.count("could not be read and were set aside") == 1
    assert "1 alert record(s)" in caplog.text


def _serve(aioclient_mock, features: list[Any]) -> None:
    """One reply for the active alerts, and no cancellations."""
    aioclient_mock.clear_requests()
    aioclient_mock.get(_ACTIVE, json=_reply(features), headers=_GEOJSON)
    aioclient_mock.get(nws_mod.NWS_ALL_BASE, json=_reply([]), headers=_GEOJSON)


async def test_records_set_aside_are_reported_once_per_run_of_them(
    hass, aioclient_mock, caplog
):
    provider = NWSProvider()
    _serve(aioclient_mock, [_record(1), None, "x"])
    for _ in range(3):
        await _poll(hass, provider)
    assert caplog.text.count("were set aside") == 1
    assert "2 alert record(s)" in caplog.text

    _serve(aioclient_mock, [_record(1)])
    await _poll(hass, provider)  # a clean poll ends the run
    _serve(aioclient_mock, [None, _record(1)])
    await _poll(hass, provider)
    assert caplog.text.count("were set aside") == 2


async def test_a_reply_of_whole_records_reports_nothing(hass, aioclient_mock, caplog):
    aioclient_mock.get(_ACTIVE, json=_reply([_record(1), _record(2)]), headers=_GEOJSON)
    assert len(await _poll(hass, NWSProvider())) == 2
    assert "set aside" not in caplog.text


@pytest.mark.parametrize(
    "how", ["not a record", "no properties", "a list for its headline"]
)
async def test_a_cancellation_that_cannot_be_read_does_not_stop_the_others(
    hass, aioclient_mock, how
):
    """An alert seen on one poll is gone from the next, and the lookup for
    cancellations holds the one that ended it beside a record that cannot
    be read."""
    provider = NWSProvider()
    aioclient_mock.get(_ACTIVE, json=_reply([_record(1)]), headers=_GEOJSON)
    (seen,) = await _poll(hass, provider)

    aioclient_mock.clear_requests()
    aioclient_mock.get(_ACTIVE, json=_reply([]), headers=_GEOJSON)
    cancel = _record(1, action="CAN", msg_type="Cancel")
    aioclient_mock.get(
        nws_mod.NWS_ALL_BASE,
        json=_reply([_damaged(how), cancel]),
        headers=_GEOJSON,
    )

    (ended,) = await _poll(hass, provider)

    assert ended.id == seen.id and ended.msg_type == "Cancel"


# ---------------------------------------------------------------------------
# Page by page
# ---------------------------------------------------------------------------


async def test_a_next_page_on_the_service_s_own_host_is_followed(hass, aioclient_mock):
    second = f"{nws_mod.NWS_API_BASE}?zone=NYZ072&cursor=abc"
    # The second page first: the stand-in answers with the first match, and
    # the first page's address is the start of the second's.
    aioclient_mock.get(second, json=_reply([_record(2)]), headers=_GEOJSON)
    aioclient_mock.get(
        _ACTIVE,
        json=_reply([_record(1)], pagination={"next": second}),
        headers=_GEOJSON,
    )

    alerts = await _poll(hass, NWSProvider())

    assert [alert.identifier[-8:] for alert in alerts] == ["0001.NEW", "0002.NEW"]
    assert [str(call[1]) for call in aioclient_mock.mock_calls] == [_ACTIVE, second]


@pytest.mark.parametrize(
    "following",
    [
        pytest.param(
            "https://elsewhere.invalid/alerts/active?cursor=abc", id="another host"
        ),
        pytest.param("http://api.weather.gov/alerts/active?cursor=abc", id="not https"),
        pytest.param(
            "https://api.weather.gov:8443/alerts/active?cursor=abc", id="another port"
        ),
        pytest.param("https://someone@api.weather.gov/alerts/active", id="a user name"),
        pytest.param(
            "https://api.weather.gov.elsewhere.invalid/alerts", id="a longer name"
        ),
        pytest.param("/alerts/active?cursor=abc", id="no host at all"),
        pytest.param("//elsewhere.invalid/alerts/active", id="no scheme"),
        pytest.param("https://[::1/alerts", id="not an address"),
        pytest.param("https://xn--/alerts", id="a name that cannot be decoded"),
    ],
)
async def test_a_next_page_anywhere_else_is_not_asked_for(
    hass, aioclient_mock, following
):
    """The pages of one reply come from where the first one did. The poll
    fails and says so, without repeating the address."""
    aioclient_mock.get(
        _ACTIVE,
        json=_reply([_record(1)], pagination={"next": following}),
        headers=_GEOJSON,
    )

    with pytest.raises(ProviderError) as raised:
        await _poll(hass, NWSProvider())

    assert str(raised.value) == "NWS API named a next page that is not on its own host"
    assert [str(call[1]) for call in aioclient_mock.mock_calls] == [_ACTIVE]


@pytest.mark.parametrize("following", [None, "", "   ", 7, ["x"], {"next": "x"}])
async def test_a_next_page_that_is_not_text_ends_the_pages(
    hass, aioclient_mock, following
):
    aioclient_mock.get(
        _ACTIVE,
        json=_reply([_record(1)], pagination={"next": following}),
        headers=_GEOJSON,
    )
    assert len(await _poll(hass, NWSProvider())) == 1


# ---------------------------------------------------------------------------
# To a size
# ---------------------------------------------------------------------------


async def test_a_reply_past_the_ceiling_is_not_read_to_its_end(
    hass, aioclient_mock, monkeypatch
):
    monkeypatch.setattr(nws_mod, "MAX_REPLY_BYTES", 4096)
    monkeypatch.setattr(nws_mod, "_REPLY_CHUNK", 512)
    body = json.dumps(_reply([_record(n) for n in range(40)]))
    assert len(body) > 4096 * 3
    aioclient_mock.get(_ACTIVE, text=body, headers=_GEOJSON)
    seen: list[int] = []
    real = nws_mod.json.loads
    monkeypatch.setattr(
        nws_mod.json, "loads", lambda data: seen.append(len(data)) or real(data)
    )

    with pytest.raises(ProviderError) as raised:
        await _poll(hass, NWSProvider())

    assert str(raised.value) == "NWS API reply is larger than 4096 bytes"
    assert seen == []  # nothing of it was parsed


async def test_a_reply_at_the_ceiling_is_read(hass, aioclient_mock, monkeypatch):
    body = json.dumps(_reply([_record(1), _record(2)]))
    monkeypatch.setattr(nws_mod, "MAX_REPLY_BYTES", len(body.encode()))
    monkeypatch.setattr(nws_mod, "_REPLY_CHUNK", 100)
    aioclient_mock.get(_ACTIVE, text=body, headers=_GEOJSON)

    assert len(await _poll(hass, NWSProvider())) == 2


def test_the_ceiling_leaves_room_for_the_largest_real_reply():
    """A full list of 300 zones on an active day is a few megabytes."""
    assert nws_mod.MAX_REPLY_BYTES == 64 * 1024 * 1024


@pytest.mark.parametrize(
    "body",
    [
        pytest.param('{"type": "FeatureColl', id="cut short"),
        pytest.param("<html>busy</html>", id="a web page"),
        pytest.param("[" * 200_000, id="nested past what can be read"),
        pytest.param("\xff\xfe\x00", id="not text"),
    ],
)
async def test_a_reply_that_is_not_json_is_reported_by_kind(hass, aioclient_mock, body):
    """As a provider error, with the kind of fault and none of the reply."""
    aioclient_mock.get(_ACTIVE, content=body.encode("latin-1"), headers=_GEOJSON)

    with pytest.raises(ProviderError) as raised:
        await _poll(hass, NWSProvider())

    assert str(raised.value).startswith("NWS API returned malformed JSON: ")
    assert len(str(raised.value)) < 80


async def test_what_the_service_says_of_a_fault_is_quoted_in_part(hass, aioclient_mock):
    """An error object arrives with status 200. Its words go into the
    failure message, which is kept and shown, so only their start does."""
    problem = {
        "type": "https://api.weather.gov/problems/" + "x" * 5000,
        "detail": "The zone list is too long. " * 500,
    }
    aioclient_mock.get(_ACTIVE, json=problem, headers=_GEOJSON)

    with pytest.raises(ProviderError) as raised:
        await _poll(hass, NWSProvider())

    message = str(raised.value)
    assert message.startswith("NWS API returned https://api.weather.gov/problems/xxx")
    assert "The zone list is too long." in message
    assert len(message) < 450


@pytest.mark.parametrize("detail", [None, 7, ["a", "b"], {"a": 1}])
async def test_a_fault_whose_words_are_not_text_is_still_reported(
    hass, aioclient_mock, detail
):
    aioclient_mock.get(
        _ACTIVE, json={"type": "problem", "detail": detail}, headers=_GEOJSON
    )
    with pytest.raises(ProviderError, match="NWS API returned problem: "):
        await _poll(hass, NWSProvider())
