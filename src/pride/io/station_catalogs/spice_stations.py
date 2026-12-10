"""Station states from SPICE kernels

Ground stations of the deep-space networks (ESA ESTRACK, NASA DSN) are not in the
SCHED locations file, which lists VLBI stations. Their positions and velocities
are published by the agencies as SPICE SPK kernels (e.g. estrack_v07.bsp,
earthstns_fx_201023.bsp), which are loaded with the metakernel of the mission.
"""

import re
import numpy as np
import spiceypy as spice
from spiceypy.utils.exceptions import NotFoundError
from astropy import time
from ..resources import load_catalog
from ...logger import log

# Station names (as in the ramping files) -> NAIF names
SPICE_STATION_NAMES: dict[str, str] = load_catalog("spice_station_names") or {}

# Earth-fixed frames accepted for station segments. ESA writes EARTH_FIXED,
# which estrack_v07.tf aliases to ITRF93
EARTH_FIXED_FRAMES = ("ITRF93", "EARTH_FIXED")

# Seconds in a Julian year (unit of the velocities of the station catalogues)
JULIAN_YEAR = 365.25 * 86400.0

_DSN = re.compile(r"^DSS-?(\d+)$")


def spice_station_name(station_name: str) -> str:
    """NAIF name of a ground station

    Uses the internal catalog of SPICE station names; a DSN name without a
    hyphen (DSS63) is written as in SPICE (DSS-63). Otherwise the name is used
    unchanged.
    """

    if station_name in SPICE_STATION_NAMES:
        return SPICE_STATION_NAMES[station_name]
    match = _DSN.match(station_name)
    if match:
        return f"DSS-{int(match.group(1)):02d}"
    return station_name


def load_station_state_from_spice(
    station_name: str, epoch: "time.Time"
) -> tuple[time.Time, np.ndarray, np.ndarray]:
    """Position and velocity of a ground station from the loaded SPK kernels

    The state is read from the SPK segment of the station that is used by SPICE
    at the given epoch (the last loaded kernel that covers it), in the
    Earth-fixed frame of the segment, without rotating it to another frame.

    :param station_name: Station name (as in the ramping files)
    :param epoch: Epoch at which the state is evaluated (reference epoch)
    :return ref_epoch: Reference epoch (UTC)
    :return position: ITRF position at the reference epoch [m]
    :return velocity: ITRF velocity [m/yr], as in the station catalogues
    """

    naif_name = spice_station_name(station_name)
    epoch = time.Time(epoch).utc
    et = float((epoch.tdb - time.Time("J2000", scale="tdb")).to("s").value)  # type: ignore

    # NAIF ID of the station (names of ESTRACK stations come from the frame
    # kernel; DSN names are built into SPICE)
    try:
        code = spice.bodn2c(naif_name)
    except NotFoundError:
        log.error(
            f"Failed to load {station_name} station from SPICE: "
            f"NAIF name {naif_name} not known (frame kernel not loaded?)"
        )
        exit(1)

    # SPK segment covering the epoch
    try:
        handle, descr, ident = spice.spksfs(code, et, 41)
    except NotFoundError:
        log.error(
            f"Failed to load {station_name} station from SPICE: no SPK data "
            f"for {naif_name} ({code}) at {epoch.isot}"
        )
        exit(1)
    _, ints = spice.dafus(descr, 2, 6)
    center, frame_code = int(ints[1]), int(ints[2])
    frame = spice.frmnam(frame_code)
    if center != 399 or frame not in EARTH_FIXED_FRAMES:
        log.error(
            f"Failed to load {station_name} station from SPICE: segment "
            f"{ident.strip()} is relative to {center} in frame "
            f"{frame or frame_code}, expected Earth (399) in one of "
            f"{EARTH_FIXED_FRAMES}"
        )
        exit(1)

    # State in the frame of the segment [km, km/s]
    result = spice.spkpvn(handle, descr, et)
    state = np.array(result[-2], dtype=float)
    position = state[:3] * 1e3
    velocity = state[3:] * 1e3 * JULIAN_YEAR

    log.debug(
        f"{station_name}: position from SPICE ({naif_name}, segment "
        f"{ident.strip()}) at {epoch.isot}"
    )

    return epoch, position, velocity
