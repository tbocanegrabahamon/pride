from ..core import Delay
from typing import TYPE_CHECKING, Any
from ...logger import log
from astropy import time
from pathlib import Path
import numpy as np
from scipy import interpolate
from ... import utils, io
from ...constants import CLIGHT
from ...external import vienna

if TYPE_CHECKING:
    from pathlib import Path
    from ...experiment.observation import Observation
    from ...station import Station

# Fallback for stations missing from the site-wise V3GR files
# (Delays: Tropospheric: backup: true, backup_model: grid)
GRID_BACKUP_MODEL = "grid"


class Tropospheric(Delay):
    """Tropospheric correction to light travel time"""

    def ensure_resources(self) -> None:
        """Check for site coordinates and site-wise tropospheric data"""

        # Define range of dates to look for tropospheric data
        date = utils.get_date_from_epoch(self.exp.initial_epoch)
        step = time.TimeDelta(1.0, format="jd")

        # Download tropospheric data files
        coverage: dict[tuple[time.Time, time.Time], Path] = {}
        while True:

            # Download V3GR file for epoch
            site_file = io.download_v3gr_file_for_epoch(
                date, self.config["data"]
            )

            # Add coverage to dictionary
            coverage[(date, date + step)] = site_file

            # Update date
            if date > self.exp.final_epoch:
                break
            date += step

        # Add coverage and source of coordinates to resources
        self.resources["coverage"] = coverage

        # Fallback for stations missing from the site-wise files: gridded
        # V3GR data, downloaded only if a station needs it
        self.use_grid_backup = bool(self.config.get("backup", False))
        if self.use_grid_backup:
            backup_model = self.config.get("backup_model")
            if backup_model != GRID_BACKUP_MODEL:
                log.error(
                    "Failed to initialize tropospheric delay: backup_model "
                    f"{backup_model!r} not available. With backup: true, set "
                    f"backup_model: {GRID_BACKUP_MODEL}"
                )
                exit(1)
        self.grid: io.V3GRGrid | None = None

        return None

    def load_resources(self) -> dict[str, dict[str, Any]]:

        resources: dict[str, dict[str, Any]] = {}
        for baseline in self.exp.baselines:

            # Check if resources are already available for this station
            station = baseline.station
            if station.name in resources:
                continue

            resources[station.name] = self.load_station_resources(
                station.name, station
            )

        return resources

    def load_station_resources(
        self, station_name: str, station: "Station | None" = None
    ) -> dict[str, Any]:
        """Load site-wise tropospheric data (V3GR) for a station

        If the station is missing from any of the site-wise files and the grid
        backup is enabled, the data are taken from the gridded V3GR files at
        the location of the station (see `load_station_resources_from_grid`).

        :param station_name: Name of the station
        :param station: Station object (needed only for the grid backup)
        :return: Interpolators of the V3GR coefficients as functions of MJD. For the grid backup, also the ellipsoidal height of the station ("h_ell"), which marks that the hydrostatic mapping function needs a height correction
        """

        # Grid backup for stations missing from the site-wise files
        if self.use_grid_backup and not all(
            io.V3GRInterface(source).has_station(station_name)
            for source in self.resources["coverage"].values()
        ):
            if station is None:
                log.error(
                    f"Failed to load tropospheric data for {station_name}: "
                    "station location needed for the grid backup"
                )
                exit(1)
            return self.load_station_resources_from_grid(station)

        # Read site-wise tropospheric data
        _site_data = []
        for source in self.resources["coverage"].values():

            # Initialize V3GR interface for source file
            v3gr_interface = io.V3GRInterface(source)

            # Extract coefficients for station
            station_coefficients = v3gr_interface.read_v3gr_data_for_station(
                station_name
            )
            _site_data.append(station_coefficients)

        data = np.array(_site_data).T

        # Interpolate coefficients
        mjd, ah, aw, dh, dw, gnh, geh, gnw, gew = data
        return {
            "ah": interpolate.interp1d(mjd, ah, kind="linear"),
            "aw": interpolate.interp1d(mjd, aw, kind="linear"),
            "dh": interpolate.interp1d(mjd, dh, kind="linear"),
            "dw": interpolate.interp1d(mjd, dw, kind="linear"),
            "gnh": interpolate.interp1d(mjd, gnh, kind="linear"),
            "geh": interpolate.interp1d(mjd, geh, kind="linear"),
            "gnw": interpolate.interp1d(mjd, gnw, kind="linear"),
            "gew": interpolate.interp1d(mjd, gew, kind="linear"),
        }

    def load_station_resources_from_grid(self, station: "Station") -> dict[str, Any]:
        """Tropospheric data for a station from the gridded V3GR files

        Used for stations missing from the site-wise files (grid backup). The
        grid files cover the experiment with a margin of 6 h. The station
        location is its catalogue position at the start of the experiment
        (tectonic motion only), as ellipsoidal (GRS80) coordinates.

        :param station: Station object
        :return: Interpolators as in `load_station_resources`, plus "h_ell"
        """

        # Download grid files (once per experiment)
        if self.grid is None:
            grid_dir = Path(self.config["data"]) / "grid"
            files = io.download_v3gr_grid_files(
                self.exp.initial_epoch, self.exp.final_epoch, grid_dir
            )
            orography = io.download_orography_file(grid_dir)
            self.grid = io.V3GRGrid(files, orography)

        # Ellipsoidal coordinates of the station
        location = station.tectonic_corrected_location(
            time.Time(self.exp.initial_epoch)
        )
        geodetic = location.to_geodetic("GRS80")
        lat = float(np.ravel(geodetic.lat.rad)[0])  # type: ignore
        lon = float(np.ravel(geodetic.lon.rad)[0])  # type: ignore
        h_ell = float(np.ravel(geodetic.height.to("m").value)[0])  # type: ignore

        log.warning(
            f"Tropospheric data for {station.name} from the gridded V3GR files "
            "(station missing from the site-wise files; grid backup)"
        )

        data = self.grid.station_series(lat, lon, h_ell).T
        mjd, ah, aw, dh, dw, gnh, geh, gnw, gew = data
        return {
            "ah": interpolate.interp1d(mjd, ah, kind="linear"),
            "aw": interpolate.interp1d(mjd, aw, kind="linear"),
            "dh": interpolate.interp1d(mjd, dh, kind="linear"),
            "dw": interpolate.interp1d(mjd, dw, kind="linear"),
            "gnh": interpolate.interp1d(mjd, gnh, kind="linear"),
            "geh": interpolate.interp1d(mjd, geh, kind="linear"),
            "gnw": interpolate.interp1d(mjd, gnw, kind="linear"),
            "gew": interpolate.interp1d(mjd, gew, kind="linear"),
            "h_ell": h_ell,
        }

    def calculate(self, obs: "Observation") -> Any:

        # Load resources for stations that are not part of the experiment
        # (e.g. uplink stations of a three-way Doppler link)
        if obs.station.name not in self.loaded_resources:
            self.loaded_resources[obs.station.name] = (
                self.load_station_resources(obs.station.name, obs.station)
            )

        # Initialization
        resources = self.loaded_resources[obs.station.name]
        mjd: np.ndarray = obs.tstamps.mjd  # type: ignore
        ah: np.ndarray = resources["ah"](mjd)
        aw: np.ndarray = resources["aw"](mjd)
        dh: np.ndarray = resources["dh"](mjd)
        dw: np.ndarray = resources["dw"](mjd)
        gnh: np.ndarray = resources["gnh"](mjd)
        geh: np.ndarray = resources["geh"](mjd)
        gnw: np.ndarray = resources["gnw"](mjd)
        gew: np.ndarray = resources["gew"](mjd)

        # Calculate geodetic coordinates of station
        assert obs.tstamps.location is not None
        coords = obs.tstamps.location.to_geodetic("GRS80")
        lat: np.ndarray = np.array(coords.lat.rad, dtype=float)  # type: ignore
        lon: np.ndarray = np.array(coords.lon.rad, dtype=float)  # type: ignore
        el: np.ndarray = obs.source_el
        az: np.ndarray = obs.source_az
        zd: np.ndarray = 0.5 * np.pi - el  # zenith distance

        # Calculate hydrostatic and wet mapping functions
        mfh, mfw = np.array(
            [
                vienna.vmf3(ah[i], aw[i], mjdi, lat[i], lon[i], zd[i])
                for i, mjdi in enumerate(mjd)
            ]
        ).T

        # Grid backup: ah is valid at zero height, so the hydrostatic mapping
        # function needs a height correction (as in vmf3_grid.f90)
        if resources.get("h_ell") is not None:
            mfh = mfh + io.hydrostatic_height_correction(el, resources["h_ell"])

        # Calculate gradient mapping function
        # SOURCE: https://doi.org/10.1007/s00190-018-1127-1
        sintan = np.sin(el) * np.tan(el)
        mgh = 1.0 / (sintan + 0.0031)
        mgw = 1.0 / (sintan + 0.0007)

        # Calculate delay
        return (
            dh * mfh
            + dw * mfw
            + mgh * (gnh * np.cos(az) + geh * np.sin(az))
            + mgw * (gnw * np.cos(az) + gew * np.sin(az))
        ) / CLIGHT
