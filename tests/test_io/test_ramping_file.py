"""User-provided frequency ramping file (Doppler: ramping_file)"""

from pathlib import Path
import shutil
import pytest
from pride import io

DATA = Path(__file__).parents[1] / "data"


def _write_config(folder: Path, ramping_file: str | None) -> Path:
    doppler = "" if ramping_file is None else f"  ramping_file: {ramping_file}\n"
    config = folder / "config.yaml"
    config.write_text(
        "Experiment: {}\nResources: {}\nDisplacements: {}\nDelays: {}\n"
        "Doppler:\n  calculate: true\n  link: three-way\n" + doppler
    )
    return config


def test_relative_path_is_taken_from_config_folder(tmp_path, monkeypatch):
    shutil.copy(DATA / "three-way.txt", tmp_path / "ramp3w.test")
    config = _write_config(tmp_path, "ramp3w.test")
    monkeypatch.chdir(Path("/"))  # The working directory must not matter
    setup = io.Setup(str(config))
    assert setup.doppler["ramping_file"] == tmp_path / "ramp3w.test"


def test_absolute_path(tmp_path):
    config = _write_config(tmp_path, str(DATA / "three-way.txt"))
    setup = io.Setup(str(config))
    assert setup.doppler["ramping_file"] == DATA / "three-way.txt"


def test_missing_file_stops(tmp_path):
    config = _write_config(tmp_path, "does-not-exist.txt")
    with pytest.raises(SystemExit):
        io.Setup(str(config))


def test_no_key_keeps_internal_file(tmp_path):
    setup = io.Setup(str(_write_config(tmp_path, None)))
    assert "ramping_file" not in setup.doppler
    internal = io.get_path_to_ramping_data_file("mex", "three-way")
    assert internal.name == "ramp3w.mex"
    assert io.get_path_to_ramping_data_file("mex", "three-way", None) == internal


def test_user_file_replaces_internal_file():
    user = DATA / "three-way.txt"
    assert io.get_path_to_ramping_data_file("juice", "three-way", user) == user
    assert io.load_ramping_data(user, "three-way") is not None
