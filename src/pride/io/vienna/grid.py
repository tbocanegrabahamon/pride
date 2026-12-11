"""Tropospheric data for a station from TU Wien's gridded V3GR files

Fallback for stations that are not in the site-wise V3GR files (e.g. Irbene, or
ESA's New Norcia in 2024). The gridded files (1 x 1 degree, every 6 hours) give
the VMF3 coefficients ah and aw, the zenith delays zhd and zwd and the
gradients Gn_h, Ge_h, Gn_w, Ge_w at each grid point:
https://vmf.geo.tuwien.ac.at/trop_products/GRID/1x1/V3GR/V3GR_OP/

The values at the station follow TU Wien's vmf3_grid.f90
(https://vmf.geo.tuwien.ac.at/codes/vmf3_grid.f90, version of 2026-05-26):
1. The four grid points around the station are selected as in vmf3_grid.f90.
2. The zenith delays of each grid point are reduced from the height of the grid
   point (orography_ell_1x1) to the ellipsoidal height of the station: zhd via
   pressure (Kouba 2008, doi:10.1007/s00190-007-0170-0), zwd with a scale
   height of 2000 m.
3. ah, aw, the reduced zenith delays and the gradients are interpolated
   bilinearly to the station.
4. The hydrostatic coefficient ah of the grid is valid at zero height: the
   hydrostatic mapping function needs Niell's (1996) height correction
   (`hydrostatic_height_correction`), which vmf3_grid.f90 also applies.

Differences from vmf3_grid.f90: (a) the mapping function is computed at the
station from the interpolated ah, aw, while vmf3_grid.f90 computes it at the
four grid points and interpolates it; (b) longitudes are unwrapped, so that
stations within 0.5 degrees of the Greenwich meridian are interpolated in
longitude (vmf3_grid.f90 effectively takes the nearest grid column there:
0.05 mm in zhd at 51.5 N, 0.2 E, checked 2026-12-11);
(c) gradients are interpolated without height reduction (vmf3_grid.f90 does not
handle gradients).
"""

from pathlib import Path
import numpy as np
from astropy import time
from ...logger import log
from .download import download_v3gr_file

V3GR_GRID_ARCHIVE_URL: str = (
    "https://vmf.geo.tuwien.ac.at/trop_products/GRID/1x1/V3GR/V3GR_OP/"
)
"""URL of archive of gridded V3GR files (yearly folders)"""

OROGRAPHY_URL: str = (
    "https://vmf.geo.tuwien.ac.at/station_coord_files/orography_ell_1x1"
)
"""Ellipsoidal heights of the 1 x 1 degree grid points [m]"""

# Grid: rows ordered by latitude (89.5 to -89.5), then longitude (0.5 to 359.5)
GRID_STEP_HOURS = 6
N_LAT = 180
N_LON = 360
LAT_GRID = 89.5 - np.arange(N_LAT, dtype=float)
LON_GRID = 0.5 + np.arange(N_LON, dtype=float)

# Niell (1996) height correction of the hydrostatic mapping function
A_HT = 2.53e-5
B_HT = 5.49e-3
C_HT = 1.14e-3


def grid_epochs(t0: "time.Time", t1: "time.Time") -> list[time.Time]:
    """Epochs of the grid files needed to interpolate between t0 and t1

    Covers [t0 - 6 h, t1 + 6 h], rounded outwards to whole 6-hour epochs, so
    that epochs slightly outside the experiment (e.g. transmission epochs of an
    uplink station) are covered too.
    """

    step = GRID_STEP_HOURS / 24.0
    mjd0 = np.floor(time.Time(t0).utc.mjd / step) * step - step  # type: ignore
    mjd1 = np.ceil(time.Time(t1).utc.mjd / step) * step + step  # type: ignore
    n = int(round((mjd1 - mjd0) / step)) + 1
    return [time.Time(mjd0 + k * step, format="mjd", scale="utc") for k in range(n)]


def grid_file_name(epoch: "time.Time") -> tuple[str, str]:
    """Year folder and file name of the gridded V3GR file of an epoch"""

    dt = time.Time(epoch).utc.to_datetime()  # type: ignore
    return f"{dt.year:04d}", f"V3GR_{dt:%Y%m%d}.H{dt.hour:02d}"


def download_v3gr_grid_files(
    t0: "time.Time", t1: "time.Time", output_directory: str | Path
) -> list[tuple[float, Path]]:
    """Download the gridded V3GR files covering an interval

    :param t0: Start of the interval (UTC)
    :param t1: End of the interval (UTC)
    :param output_directory: Cache directory (files go in yearly folders)
    :return: MJD and path of each file
    """

    files: list[tuple[float, Path]] = []
    for epoch in grid_epochs(t0, t1):
        year, name = grid_file_name(epoch)
        path = download_v3gr_file(
            f"{V3GR_GRID_ARCHIVE_URL}{year}/{name}", Path(output_directory) / year
        )
        files.append((float(epoch.mjd), path))  # type: ignore
    return files


def download_orography_file(output_directory: str | Path) -> Path:
    """Download the orography file of the 1 x 1 degree grid"""

    return download_v3gr_file(OROGRAPHY_URL, output_directory)


def grid_points(
    lat_deg: float, lon_deg: float
) -> tuple[list[int], tuple[float, float], tuple[float, float]]:
    """Four grid points around a location, selected as in vmf3_grid.f90

    :param lat_deg: Latitude [deg]
    :param lon_deg: Longitude [deg]
    :return rows: Row index (0-based) of points 1-4 in the grid files. Points 1
    and 2 share latitude lat1, points 3 and 4 share lat2; points 1 and 3 share
    longitude lon1, points 2 and 4 share lon2
    :return lats: (lat1, lat2) [deg]
    :return lons: (lon1, lon2) [deg], unwrapped so that lon1 <= lon <= lon2 or
    lon2 <= lon <= lon1 (lon in [0, 360))
    """

    lon_deg = lon_deg % 360.0

    dlat = lat_deg - LAT_GRID
    i1 = int(np.argmin(np.abs(dlat)))
    i2 = i1 - (1 if dlat[i1] >= 0.0 else -1)  # Fortran sign(1, x): +1 for x = 0
    i2 = min(max(i2, 0), N_LAT - 1)

    dlon = lon_deg - LON_GRID
    j1 = int(np.argmin(np.abs(dlon)))
    side = 1 if dlon[j1] >= 0.0 else -1
    j2 = (j1 + side) % N_LON
    lon1 = float(LON_GRID[j1])
    lon2 = lon1 + side  # Unwrapped

    rows = [i1 * N_LON + j1, i1 * N_LON + j2, i2 * N_LON + j1, i2 * N_LON + j2]
    return rows, (float(LAT_GRID[i1]), float(LAT_GRID[i2])), (lon1, lon2)


def reduce_zenith_delays(
    zhd: np.ndarray,
    zwd: np.ndarray,
    h_grid: np.ndarray,
    lat: float,
    h_ell: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Reduce zenith delays from grid-point height to station height

    As in vmf3_grid.f90: zhd -> pressure at the grid point, pressure lifted to
    the station height, pressure -> zhd (Kouba 2008); zwd with an exponential
    of scale height 2000 m.

    :param zhd: Zenith hydrostatic delay at the grid points [m]
    :param zwd: Zenith wet delay at the grid points [m]
    :param h_grid: Ellipsoidal height of the grid points [m]
    :param lat: Ellipsoidal latitude of the station [rad]
    :param h_ell: Ellipsoidal height of the station [m]
    :return: zhd, zwd at the station height [m]
    """

    p_grid = (zhd / 0.0022768) * (
        1.0 - 0.00266 * np.cos(2.0 * lat) - 0.00000028 * h_grid
    )
    p_site = p_grid * (1.0 - 0.0000226 * (h_ell - h_grid)) ** 5.225
    zhd_site = 0.0022768 * p_site / (
        1.0 - 0.00266 * np.cos(2.0 * lat) - 0.00000028 * h_ell
    )
    zwd_site = zwd * np.exp(-(h_ell - h_grid) / 2000.0)
    return zhd_site, zwd_site


def hydrostatic_height_correction(el: np.ndarray, h_ell: float) -> np.ndarray:
    """Niell (1996) height correction of the hydrostatic mapping function

    Added to the hydrostatic mapping function computed from the coefficient ah
    of the grid, which is valid at zero height (vmf3_grid.f90).

    :param el: Elevation [rad]
    :param h_ell: Ellipsoidal height of the station [m]
    """

    sine = np.sin(el)
    coef = 1.0 / sine - (1.0 + (A_HT / (1.0 + B_HT / (1.0 + C_HT)))) / (
        sine + (A_HT / (sine + B_HT / (sine + C_HT)))
    )
    return coef * h_ell / 1000.0


class V3GRGrid:
    """Gridded V3GR data at a station

    :param files: MJD and path of each gridded V3GR file (see `download_v3gr_grid_files`)
    :param orography_file: Path to orography_ell_1x1
    """

    def __init__(self, files: list[tuple[float, Path]], orography_file: Path) -> None:

        self.files = sorted(files)
        self.orography = np.loadtxt(orography_file, dtype=float)
        if self.orography.shape != (N_LAT * N_LON,):
            log.error(
                f"Failed to load orography file {orography_file}: "
                f"{self.orography.size} values, expected {N_LAT * N_LON}"
            )
            exit(1)
        self._data: dict[Path, np.ndarray] = {}

        return None

    def _read(self, path: Path) -> np.ndarray:
        """Contents of a grid file (cached): lat lon ah aw zhd zwd Gn_h Ge_h Gn_w Ge_w"""

        if path not in self._data:
            data = np.loadtxt(path, comments=("!", "%"), dtype=float)
            if data.shape != (N_LAT * N_LON, 10):
                log.error(
                    f"Failed to load gridded V3GR file {path}: shape "
                    f"{data.shape}, expected {(N_LAT * N_LON, 10)}"
                )
                exit(1)
            self._data[path] = data
        return self._data[path]

    def station_series(self, lat: float, lon: float, h_ell: float) -> np.ndarray:
        """Tropospheric data at a station for each grid epoch

        Returns the same quantities, in the same units, as
        `V3GRInterface.read_v3gr_data_for_station`, one row per grid epoch:
        mjd, ah, aw, zhd [m], zwd [m], gnh, geh, gnw, gew [m]. zhd and zwd are
        valid at the station height; ah is valid at zero height (see
        `hydrostatic_height_correction`).

        :param lat: Ellipsoidal latitude [rad]
        :param lon: Ellipsoidal longitude [rad]
        :param h_ell: Ellipsoidal height [m]
        """

        lat_deg = float(np.degrees(lat))
        lon_deg = float(np.degrees(lon)) % 360.0
        rows, (lat1, lat2), (lon1, lon2) = grid_points(lat_deg, lon_deg)
        h_grid = self.orography[rows]

        # Bilinear weights of points 1-4 (vmf3_grid.f90: longitude first)
        wlon = 0.0 if lon1 == lon2 else (lon_deg - lon1) / (lon2 - lon1)
        wlat = 0.0 if lat1 == lat2 else (lat_deg - lat1) / (lat2 - lat1)
        weights = np.array(
            [
                (1.0 - wlon) * (1.0 - wlat),
                wlon * (1.0 - wlat),
                (1.0 - wlon) * wlat,
                wlon * wlat,
            ]
        )

        series = []
        for mjd, path in self.files:

            points = self._read(path)[rows]

            # Sanity: coordinates of the selected rows
            if not (
                np.allclose(points[:, 0], [lat1, lat1, lat2, lat2])
                and np.allclose(points[:, 1] % 360.0, np.array([lon1, lon2, lon1, lon2]) % 360.0)
            ):
                log.error(f"Unexpected grid layout in {path}")
                exit(1)

            zhd, zwd = reduce_zenith_delays(
                points[:, 4], points[:, 5], h_grid, lat, h_ell
            )
            ah, aw = weights @ points[:, 2], weights @ points[:, 3]
            gradients = weights @ points[:, 6:10] * 1e-3  # mm -> m
            series.append([mjd, ah, aw, weights @ zhd, weights @ zwd, *gradients])

        return np.array(series)
