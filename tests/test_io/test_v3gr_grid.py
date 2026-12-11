"""Gridded V3GR data (troposphere fallback for stations missing from V3GR)"""

from pathlib import Path
import numpy as np
import pytest
from astropy import time
from scipy import interpolate
from pride import io
from pride.io.vienna import grid as g

MJD0 = 60541.0  # 2024-08-19 00:00 UTC


def synthetic_fields(k: int) -> np.ndarray:
    """Smooth synthetic grid for epoch k (6 h steps): lat lon ah aw zhd zwd Gn_h Ge_h Gn_w Ge_w"""

    lat, lon = np.meshgrid(g.LAT_GRID, g.LON_GRID, indexing="ij")
    lat, lon = lat.ravel(), lon.ravel()
    rl, rn = np.radians(lat), np.radians(lon)
    return np.column_stack(
        [
            lat,
            lon,
            0.00120 + 0.00005 * np.cos(rl) + 0.000001 * k,
            0.00050 + 0.00010 * np.sin(rn) * np.cos(rl),
            2.30 - 0.05 * np.sin(rl) ** 2 + 0.01 * np.sin(2 * rn) + 0.002 * k,
            0.05 + 0.20 * np.cos(rl) ** 2 + 0.01 * np.cos(3 * rn) - 0.003 * k,
            0.3 * np.sin(rn),
            -0.2 * np.cos(rl),
            0.1 * np.cos(rn),
            0.05 * k * np.sin(rl),
        ]
    )


def synthetic_orography() -> np.ndarray:
    lat, lon = np.meshgrid(g.LAT_GRID, g.LON_GRID, indexing="ij")
    return (300.0 + 200.0 * np.cos(np.radians(lat)) * np.sin(np.radians(2 * lon))).ravel()


def write_synthetic_grid(folder: Path) -> tuple[list[tuple[float, Path]], Path]:
    """Synthetic grid files in the layout of TU Wien's files"""

    files = []
    year = folder / "2024"
    year.mkdir(parents=True)
    for k in range(4):
        path = year / f"V3GR_20240819.H{6 * k:02d}"
        header = "! Data_types:         V3GR (lat lon ah aw zhd zwd Gn_h Ge_h Gn_w Ge_w)\n! Synthetic test grid"
        np.savetxt(path, synthetic_fields(k), fmt="%.10f", header=header, comments="")
        files.append((MJD0 + 0.25 * k, path))
    orography = folder / "orography_ell_1x1"
    np.savetxt(orography, synthetic_orography(), fmt="%.10f")
    return files, orography


# Reference values from TU Wien's vmf3_grid.f90 (2026-05-26 version), run on
# the synthetic grid above with a small driver (gfortran, marcopolo,
# 2026-12-11): mjd, lat [deg], lon [deg], h_ell [m] -> zhd, zwd [m]
VMF3_GRID_REFERENCE = [
    (60541.1, -31.0482, 116.1915, 252.0, 2.2561238383687803, 0.19657794037985657),
    (60541.37, 57.5535, 21.8546, 87.0, 2.3522490579573105, 0.12382609103842608),
    (60541.6, -42.8037, 147.4405, 41.0, 2.306550139780666, 0.1616551750295047),
    (60541.2, 49.145, 12.8775, 670.0, 2.194567216695034, 0.12055793277866904),
    (60541.55, -25.8897, 27.6853, 1416.0, 2.0522839997747537, 0.12725184668899786),
    (60541.3, 10.5, 20.5, 100.0, 2.398140523277245, 0.28825451280086395),
]


@pytest.fixture(scope="module")
def synthetic_grid(tmp_path_factory):
    files, orography = write_synthetic_grid(tmp_path_factory.mktemp("grid"))
    return io.V3GRGrid(files, orography)


@pytest.mark.parametrize(["mjd", "lat", "lon", "h", "zhd_ref", "zwd_ref"], VMF3_GRID_REFERENCE)
def test_zenith_delays_match_vmf3_grid(synthetic_grid, mjd, lat, lon, h, zhd_ref, zwd_ref):
    series = synthetic_grid.station_series(np.radians(lat), np.radians(lon), h).T
    zhd = interpolate.interp1d(series[0], series[3])(mjd)
    zwd = interpolate.interp1d(series[0], series[4])(mjd)
    assert zhd == pytest.approx(zhd_ref, abs=1e-9)
    assert zwd == pytest.approx(zwd_ref, abs=1e-9)


def test_gradients_are_bilinear_and_in_metres(synthetic_grid):
    # On a grid point: the gradients are those of the point, converted mm -> m
    series = synthetic_grid.station_series(np.radians(10.5), np.radians(20.5), 0.0)
    row = (89 - 10) * g.N_LON + 20
    for k in range(4):
        np.testing.assert_allclose(series[k, 5:9], synthetic_fields(k)[row, 6:10] * 1e-3)


def test_no_height_change_on_grid_point(synthetic_grid):
    row = (89 - 10) * g.N_LON + 20
    h = synthetic_orography()[row]
    series = synthetic_grid.station_series(np.radians(10.5), np.radians(20.5), h)
    np.testing.assert_allclose(series[0, 3:5], synthetic_fields(0)[row, 4:6], atol=1e-9)  # Files rounded to 1e-10


@pytest.mark.parametrize(
    ["lat", "lon", "lats", "lons"],
    [
        (-31.0482, 116.1915, (-31.5, -30.5), (116.5, 115.5)),
        (57.5535, 21.8546, (57.5, 58.5), (21.5, 22.5)),
        (51.48, 0.2, (51.5, 50.5), (0.5, -0.5)),  # Unwrapped across 0/360
        (51.48, 359.8, (51.5, 50.5), (359.5, 360.5)),
        (89.8, 45.3, (89.5, 89.5), (45.5, 44.5)),  # Latitude clamped at the edge
    ],
)
def test_grid_points(lat, lon, lats, lons):
    rows, lat12, lon12 = g.grid_points(lat, lon)
    assert lat12 == lats
    assert lon12 == lons
    i1 = int(round(89.5 - lats[0]))
    j2 = int(round((lons[1] - 0.5) % 360))
    assert rows[1] == i1 * g.N_LON + j2


def test_height_correction():
    # Zero at zero height, positive and growing towards the horizon
    el = np.radians([5.0, 10.0, 30.0, 90.0])
    np.testing.assert_allclose(g.hydrostatic_height_correction(el, 0.0), 0.0)
    corr = g.hydrostatic_height_correction(el, 1000.0)
    assert np.all(np.diff(corr) < 0.0) and corr[-1] == pytest.approx(0.0, abs=1e-12)


def test_grid_epochs_cover_interval_with_margin():
    t0 = time.Time("2024-08-19T18:00:00", scale="utc")
    t1 = time.Time("2024-08-19T18:29:00", scale="utc")
    epochs = [e.isot for e in g.grid_epochs(t0, t1)]
    assert epochs == [
        "2024-08-19T12:00:00.000",
        "2024-08-19T18:00:00.000",
        "2024-08-20T00:00:00.000",
        "2024-08-20T06:00:00.000",
    ]
    assert g.grid_file_name(time.Time("2024-08-20T06:00:00", scale="utc")) == (
        "2024",
        "V3GR_20240820.H06",
    )


def test_has_station(tmp_path):
    site = tmp_path / "2024233.v3gr_r"
    site.write_text("! comment\nHOBART12  60543.00  0.00120 0.00050 2.2 0.1 1000 10 5 0 0 0 0\n")
    v3gr = io.V3GRInterface(site)
    assert v3gr.has_station("HOBART12")
    assert not v3gr.has_station("NWNORCIA")
