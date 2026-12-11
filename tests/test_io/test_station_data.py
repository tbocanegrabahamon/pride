"""6-hourly V3GR rows and axis offset from locations.dat"""

import numpy as np
import pytest
from pride import io
from pride.io.station_catalogs import loaders

SITE = """! V3GR test file
HOBART12  60542.00  0.00123359  0.00046900  2.2316  0.0828  1012.76  8.1  6.2  0.1  0.2  0.3  0.4
CEDUNA    60542.00  0.00123000  0.00050000  2.2000  0.0900  1000.00  9.0  7.0  0.0  0.0  0.0  0.0
HOBART12  60542.25  0.00123347  0.00060400  2.2290  0.0901  1006.83  9.4  6.5  0.5  0.6  0.7  0.8
HOBART12  60542.50  0.00123227  0.00054200  2.2275  0.0950  1005.00  10.0  7.0  0.0  0.0  0.0  0.0
HOBART12  60542.75  0.00122892  0.00059000  2.2260  0.1000  1004.00  9.0  7.5  0.0  0.0  0.0  0.0
"""


@pytest.fixture
def site_file(tmp_path):
    path = tmp_path / "2024233.v3gr_r"
    path.write_text(SITE)
    return io.V3GRInterface(path)


def test_all_epochs_are_read(site_file):
    rows = site_file.read_v3gr_rows_for_station("HOBART12")
    assert [r[0] for r in rows] == [60542.0, 60542.25, 60542.5, 60542.75]
    # Same units as the single-row reader: gradients mm -> m
    assert rows[1][5:] == pytest.approx([0.5e-3, 0.6e-3, 0.7e-3, 0.8e-3])
    assert rows[0] == site_file.read_v3gr_data_for_station("HOBART12")


def test_all_weather_epochs_are_read(site_file):
    rows = site_file.read_atmospheric_rows_at_station("HOBART12")
    assert [r[:2] for r in rows] == [
        [60542.0, 1012.76], [60542.25, 1006.83], [60542.5, 1005.0], [60542.75, 1004.0]
    ]
    assert rows[0] == site_file.read_atmospheric_conditions_at_station("HOBART12")


def test_missing_station_stops(site_file):
    with pytest.raises(SystemExit):
        site_file.read_v3gr_rows_for_station("IRBENE")


def test_sorted_unique_rows():
    rows = [[60543.0, 3.0], [60542.25, 2.0], [60542.0, 1.0], [60543.0, 3.0]]
    np.testing.assert_array_equal(
        io.sorted_unique_rows(rows), [[60542.0, 1.0], [60542.25, 2.0], [60543.0, 3.0]]
    )


def test_axis_offset_from_locations():
    # CEDUNA: not in antenna-info.txt; locations.dat: ALTAZ, AXISOFF 0.0024 m
    assert io.AntennaParameters.from_catalog_missing_ok("CEDUNA") is None
    antenna = io.AntennaParameters.axis_offset_from_locations("CEDUNA")
    assert antenna is not None
    assert antenna.mount_type == "MO_AZEL"
    assert antenna.AO == pytest.approx(0.0024)
    assert not antenna.has_thermal_parameters
    assert antenna.source == "locations.dat"


def test_antenna_info_entries_keep_thermal_parameters():
    antenna = io.AntennaParameters.from_catalog_missing_ok("HOBART12")
    assert antenna is not None
    assert antenna.has_thermal_parameters and antenna.source == "antenna-info.txt"


@pytest.mark.parametrize(
    ["name", "expected"],
    [
        ("CEDUNA", ("ALTAZ", 0.0024)),
        ("TORUN", ("ALTAZ", 0.0)),
        ("HARTRAO", (None, 6.6934)),  # No AXISTYPE in the entry
        ("NOSUCHSTATION", (None, None)),
    ],
)
def test_load_axis_from_catalog(name, expected):
    axis_type, offset = loaders.load_axis_from_catalog(name)
    assert axis_type == expected[0]
    assert offset == (None if expected[1] is None else pytest.approx(expected[1]))


def test_no_axis_type_means_no_axis_offset():
    # HARTRAO is equatorial: guessing ALTAZ from a missing AXISTYPE would be wrong
    assert io.AntennaParameters.axis_offset_from_locations("HARTRAO") is None
