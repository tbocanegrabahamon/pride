"""Ground-station states from SPICE kernels (uplink stations)"""

from pathlib import Path
import numpy as np
import pytest
import spiceypy as spice
from astropy import time
from pride import io

KERNELS = Path.home() / ".pride" / "spice" / "juice"
ESTRACK_FK = KERNELS / "fk" / "estrack_v07.tf"
ESTRACK_SPK = KERNELS / "spk" / "estrack_v07.bsp"
DSN_SPK = KERNELS / "spk" / "earthstns_fx_201023.bsp"
EPOCH = time.Time("2024-08-19T18:00:00", scale="utc")

needs_kernels = pytest.mark.skipif(
    not all(k.is_file() for k in (ESTRACK_FK, ESTRACK_SPK, DSN_SPK)),
    reason="Station kernels not downloaded (JUICE metakernel)",
)


@pytest.fixture
def station_kernels():
    for kernel in (ESTRACK_FK, ESTRACK_SPK, DSN_SPK):
        spice.furnsh(str(kernel))
    yield
    spice.kclear()


@pytest.mark.parametrize(
    ["name", "naif"],
    [
        ("NWNORCIA", "NEW_NORCIA"),
        ("DSS63", "DSS-63"),
        ("DSS-14", "DSS-14"),
        ("DSS5", "DSS-05"),
        ("CEBREROS", "CEBREROS"),
        ("MALARGUE", "MALARGUE"),
    ],
)
def test_spice_station_name(name, naif):
    assert io.spice_station_name(name) == naif


@needs_kernels
def test_new_norcia_is_esa_position(station_kernels):
    # estrack_v07.bsp, NEW_NORCIA (398990): fixed position, no velocity
    epoch, x, v = io.load_station_state_from_spice("NWNORCIA", EPOCH)
    assert epoch == EPOCH
    np.testing.assert_allclose(
        x, [-2414063.903, 4907870.442, -3270605.298], atol=1e-3
    )
    np.testing.assert_allclose(v, 0.0, atol=1e-9)


@needs_kernels
def test_dsn_station_has_velocity(station_kernels):
    # earthstns_fx_201023.bsp gives constant velocities (a few cm/yr)
    _, x, v = io.load_station_state_from_spice("DSS63", EPOCH)
    assert 6.37e6 < np.linalg.norm(x) < 6.38e6
    assert 0.005 < np.linalg.norm(v) < 0.1  # m/yr


@needs_kernels
def test_dsn_station_agrees_with_locations_file(station_kernels):
    # Same antenna from two catalogues, propagated to the same epoch: they
    # agree to some decimetres: 0.25 m for DSS63 (2026-12-10; different ITRF
    # realisations and epochs). The tolerance catches gross mistakes only
    _, x, _ = io.load_station_state_from_spice("DSS63", EPOCH)
    ref_epoch = io.load_reference_epoch_for_station_catalog("DSS63")
    x0 = io.load_station_coordinates_from_catalog("DSS63")
    v0 = io.load_station_velocity_from_catalog("DSS63")
    dt = (EPOCH - ref_epoch).to("year").value  # type: ignore
    assert np.linalg.norm(x - (x0 + v0 * dt)) < 0.5


@needs_kernels
def test_unknown_station_stops(station_kernels):
    with pytest.raises(SystemExit):
        io.load_station_state_from_spice("NOSUCHSTATION", EPOCH)
