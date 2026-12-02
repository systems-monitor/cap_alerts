"""NWS setup and reconfigure steps."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from typing import Any

from homeassistant.config_entries import ConfigEntry, ConfigFlowResult
from homeassistant.const import PERCENTAGE, UnitOfLength
from homeassistant.core import HomeAssistant
from homeassistant.helpers.selector import (
    NumberSelector,
    NumberSelectorConfig,
    NumberSelectorMode,
)

from ..const import (
    CONF_GPS_LOC,
    CONF_HYSTERESIS_PCT,
    CONF_LOCAL_ZONES,
    CONF_PROVIDER,
    CONF_RADIUS_KM,
    CONF_REMEMBER_LOCKS,
    CONF_TRACKER_ENTITY,
    CONF_ZONE_ID,
    DEFAULT_HYSTERESIS_PCT,
    DEFAULT_RADIUS_KM,
)
from ..providers.gps import parse_gps
from ..providers.nws_matching import matching_zones, nearby_zones
from ..providers.nws_offset import MILE_KM
from ..providers.nws_zone_data import ZoneDataUnavailableError, async_get_zone_data
from ..schema import vol
from .common import (
    OptionsSchema,
    ScopedEntryFlowMixin,
    _gps_schema,
    _home_gps,
    _tracker_schema,
    _validate_gps,
)

_ZONE_RE = re.compile(r"^[A-Za-z]{2}[CZ]\d{3}(,[A-Za-z]{2}[CZ]\d{3})*$")


def _validate_zone(value: str) -> tuple[str, str | None]:
    """Validate zone ID(s). Returns (cleaned, error_key_or_None)."""
    cleaned = value.strip().upper()
    if not _ZONE_RE.match(cleaned):
        return value, "invalid_zone"
    return cleaned, None


class NWSFlowMixin(ScopedEntryFlowMixin):
    """NWS steps, mixed into the domain's flow handler.

    Subclasses ``ConfigFlow`` without a ``domain`` so nothing registers here —
    only the composed handler in ``__init__.py`` claims the domain.
    """

    # ── NWS setup ──

    async def async_step_nws(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """NWS location type menu."""
        return self.async_show_menu(
            step_id="nws",
            # "user" is the back edge: a menu option's id dispatches to
            # ``async_step_<id>``, and nothing requires it to point forward
            # (issue #140). Last, so forward actions keep the prominent slots.
            menu_options=["nws_zone", "nws_gps_loc", "nws_gps_tracker", "user"],
        )

    async def async_step_nws_zone(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        errors: dict[str, str] = {}
        if user_input is not None:
            zone_id, err = _validate_zone(user_input[CONF_ZONE_ID])
            if err:
                errors["base"] = err
            else:
                data = {CONF_PROVIDER: "nws", CONF_ZONE_ID: zone_id}
                if err := await self._async_validate_scope(data):
                    errors["base"] = err
                else:
                    return await self._async_create_scoped_entry(data)
        return self.async_show_form(
            step_id="nws_zone",
            data_schema=vol.Schema({vol.Required(CONF_ZONE_ID): str}),
            errors=errors,
        )

    async def async_step_nws_gps_loc(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        errors: dict[str, str] = {}
        local = bool(user_input and user_input.get(CONF_LOCAL_ZONES))
        if user_input is not None:
            gps, err = _validate_gps(user_input[CONF_GPS_LOC])
            if err:
                errors["base"] = err
            else:
                data = {CONF_PROVIDER: "nws", CONF_GPS_LOC: gps}
                # Local mode (#316): the position is checked against the
                # zone dataset here. Asking NWS whether it serves the point
                # would send the point.
                if local:
                    err = await _async_local_position_error(
                        self.hass, gps, DEFAULT_RADIUS_KM
                    )
                else:
                    err = await self._async_validate_scope(data)
                if err:
                    errors["base"] = err
                else:
                    return await self._async_create_scoped_entry(
                        data, {CONF_LOCAL_ZONES: True} if local else None
                    )
        # A form shown again keeps what was entered. A box that came back
        # unticked after an error would send the coordinates on the next try.
        entered = user_input.get(CONF_GPS_LOC) if user_input else None
        return self.async_show_form(
            step_id="nws_gps_loc",
            data_schema=_gps_schema(entered or _home_gps(self.hass)).extend(
                {vol.Optional(CONF_LOCAL_ZONES, default=local): bool}
            ),
            errors=errors,
        )

    async def async_step_nws_gps_tracker(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        errors: dict[str, str] = {}
        local = bool(user_input and user_input.get(CONF_LOCAL_ZONES))
        if user_input is not None:
            data = {
                CONF_PROVIDER: "nws",
                CONF_TRACKER_ENTITY: user_input[CONF_TRACKER_ENTITY],
            }
            # Local mode (#316) chosen here, and not afterwards in the
            # options, so that the entry's first poll does not send the
            # tracker's position.
            if local and (err := await _async_zone_data_error(self.hass)):
                errors["base"] = err
            else:
                return await self._async_create_scoped_entry(
                    data, {CONF_LOCAL_ZONES: True} if local else None
                )
        entered = user_input.get(CONF_TRACKER_ENTITY) if user_input else None
        return self.async_show_form(
            step_id="nws_gps_tracker",
            data_schema=_tracker_schema(entered).extend(
                {vol.Optional(CONF_LOCAL_ZONES, default=local): bool}
            ),
            errors=errors,
        )

    # ── NWS reconfigure ──

    async def async_step_reconfigure_nws(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        return self.async_show_menu(
            step_id="reconfigure_nws",
            menu_options=[
                "reconfigure_nws_zone",
                "reconfigure_nws_gps_loc",
                "reconfigure_nws_gps_tracker",
                "reconfigure",
            ],
        )

    async def async_step_reconfigure_nws_zone(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        errors: dict[str, str] = {}
        entry = self._get_reconfigure_entry()
        if user_input is not None:
            zone_id, err = _validate_zone(user_input[CONF_ZONE_ID])
            if err:
                errors["base"] = err
            else:
                new_data = {CONF_PROVIDER: "nws", CONF_ZONE_ID: zone_id}
                if err := await self._async_validate_scope(new_data):
                    errors["base"] = err
                else:
                    return await self._async_update_scoped_entry(entry, new_data)
        return self.async_show_form(
            step_id="reconfigure_nws_zone",
            data_schema=vol.Schema(
                {
                    vol.Required(
                        CONF_ZONE_ID, default=entry.data.get(CONF_ZONE_ID, "")
                    ): str,
                }
            ),
            errors=errors,
        )

    async def async_step_reconfigure_nws_gps_loc(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        errors: dict[str, str] = {}
        entry = self._get_reconfigure_entry()
        if user_input is not None:
            gps, err = _validate_gps(user_input[CONF_GPS_LOC])
            if err:
                errors["base"] = err
            else:
                new_data = {CONF_PROVIDER: "nws", CONF_GPS_LOC: gps}
                # An entry in local mode (#316) does not send its new
                # position to NWS to have it checked either.
                if entry.options.get(CONF_LOCAL_ZONES):
                    err = await _async_local_position_error(
                        self.hass,
                        gps,
                        _stored_number(
                            entry.options, CONF_RADIUS_KM, DEFAULT_RADIUS_KM
                        ),
                    )
                else:
                    err = await self._async_validate_scope(new_data)
                if err:
                    errors["base"] = err
                else:
                    return await self._async_update_scoped_entry(entry, new_data)
        return self.async_show_form(
            step_id="reconfigure_nws_gps_loc",
            data_schema=_gps_schema(
                entry.data.get(CONF_GPS_LOC) or _home_gps(self.hass)
            ),
            errors=errors,
        )

    async def async_step_reconfigure_nws_gps_tracker(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        entry = self._get_reconfigure_entry()
        if user_input is not None:
            new_data = {
                CONF_PROVIDER: "nws",
                CONF_TRACKER_ENTITY: user_input[CONF_TRACKER_ENTITY],
            }
            return await self._async_update_scoped_entry(entry, new_data)
        return self.async_show_form(
            step_id="reconfigure_nws_gps_tracker",
            data_schema=_tracker_schema(
                default=entry.data.get(CONF_TRACKER_ENTITY, "")
            ),
        )


# ---------------------------------------------------------------------------
# Options: local mode (#316)
# ---------------------------------------------------------------------------

# The radius as the form shows it, in the instance's unit of length. It is
# stored as ``radius_km``: every distance in the code is in kilometres.
CONF_RADIUS = "radius"

# Who holds the zone dataset while a form checks that it can be used.
_OPTIONS_HOLDER = "options-flow"
# No two places are farther apart; the provider reads a wider radius as this.
_FARTHEST_KM = 20_000.0


def _in_miles(hass: HomeAssistant) -> bool:
    return hass.config.units.length_unit == UnitOfLength.MILES


def _stored_number(options: Mapping[str, Any], key: str, default: float) -> float:
    """A stored number, or the default when what is stored is not one."""
    value = options.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return default
    return float(value) if math.isfinite(value) else default


def local_options_schema(hass: HomeAssistant, entry: ConfigEntry) -> OptionsSchema:
    """The local-mode fields, for an entry located by coordinates or a tracker.

    An entry configured by zone already asks by zone and gets none. A fixed
    location does not move, so it gets the switch and the radius only: the
    hysteresis and the remembering of lock records are for trackers.
    """
    data, options = entry.data, entry.options
    if data.get(CONF_ZONE_ID) or not (
        data.get(CONF_GPS_LOC) or data.get(CONF_TRACKER_ENTITY)
    ):
        return {}
    miles = _in_miles(hass)
    radius_km = _stored_number(options, CONF_RADIUS_KM, DEFAULT_RADIUS_KM)
    schema: OptionsSchema = {
        vol.Optional(
            CONF_LOCAL_ZONES, default=bool(options.get(CONF_LOCAL_ZONES, False))
        ): bool,
        vol.Optional(
            CONF_RADIUS,
            default=round(radius_km / MILE_KM if miles else radius_km, 1),
        ): NumberSelector(
            NumberSelectorConfig(
                min=0,
                step="any",
                mode=NumberSelectorMode.BOX,
                unit_of_measurement=(
                    UnitOfLength.MILES if miles else UnitOfLength.KILOMETERS
                ),
            )
        ),
    }
    if data.get(CONF_TRACKER_ENTITY):
        schema[
            vol.Optional(
                CONF_HYSTERESIS_PCT,
                default=_stored_number(
                    options, CONF_HYSTERESIS_PCT, DEFAULT_HYSTERESIS_PCT
                ),
            )
        ] = NumberSelector(
            NumberSelectorConfig(
                min=0,
                max=100,
                step=1,
                mode=NumberSelectorMode.BOX,
                unit_of_measurement=PERCENTAGE,
            )
        )
        schema[
            vol.Optional(
                CONF_REMEMBER_LOCKS,
                default=bool(options.get(CONF_REMEMBER_LOCKS, True)),
            )
        ] = bool
    return schema


def store_local_options(hass: HomeAssistant, data: dict[str, Any]) -> None:
    """Turn the form's radius into the stored one, in kilometres."""
    radius = data.pop(CONF_RADIUS, None)
    if radius is not None:
        data[CONF_RADIUS_KM] = round(
            float(radius) * MILE_KM if _in_miles(hass) else float(radius), 3
        )


async def async_validate_options(
    hass: HomeAssistant, entry: ConfigEntry, user_input: Mapping[str, Any]
) -> str | None:
    """Refuse a radius that is not one, and local mode without its dataset.

    Local mode never falls back to asking by point, so an entry switched to
    it without the zone data file would fail every poll. The file is read
    here, as the entry will read it, and let go of again.
    """
    radius = user_input.get(CONF_RADIUS)
    if radius is not None and (
        isinstance(radius, bool)
        or not isinstance(radius, (int, float))
        or not math.isfinite(radius)
        or radius < 0
    ):
        return "invalid_radius"
    if user_input.get(CONF_LOCAL_ZONES):
        return await _async_zone_data_error(hass)
    return None


async def _async_zone_data_error(hass: HomeAssistant) -> str | None:
    """``zone_data_unavailable`` when the dataset cannot be used, else ``None``."""
    zone_data = async_get_zone_data(hass)
    try:
        await zone_data.async_acquire(_OPTIONS_HOLDER)
    except ZoneDataUnavailableError:
        return "zone_data_unavailable"
    finally:
        zone_data.release(_OPTIONS_HOLDER)
    return None


async def _async_local_position_error(
    hass: HomeAssistant, gps: str, radius_km: float
) -> str | None:
    """Check a fixed position against the zone dataset, and never with NWS.

    What asking NWS answers is whether the point is one it serves. The same
    is worked out here: whether the position is in a zone, counted as an
    alert is counted, or any zone is within the entry's radius of it, so that
    the entry can ever have an alert. A position typed with a sign missing is
    far from every zone and is refused, as NWS refuses it.
    """
    position = parse_gps(gps)
    if position is None:
        return "invalid_gps"
    zone_data = async_get_zone_data(hass)
    try:
        zones = await zone_data.async_acquire(_OPTIONS_HOLDER)
        lat, lon = position
        reach = min(radius_km, _FARTHEST_KM)

        def served() -> bool:
            # At radius 0 nothing is "nearby": the position has to be in a
            # zone, and ``matching_zones`` allows it the same few hundred
            # metres past a simplified outline that placing an alert does.
            return bool(matching_zones(zones, lat, lon)) or bool(
                nearby_zones(zones, lat, lon, reach)
            )

        is_served = await hass.async_add_executor_job(served)
    except ZoneDataUnavailableError:
        return "zone_data_unavailable"
    except ValueError:
        return "invalid_gps"
    finally:
        zone_data.release(_OPTIONS_HOLDER)
    return None if is_served else "point_not_served"
