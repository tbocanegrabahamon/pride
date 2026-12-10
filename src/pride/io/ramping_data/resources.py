from ..resources import internal_catalog_path, internal_parameter
from pathlib import Path
from typing import Literal
from ...logger import log

FREQUENCY_RAMPING_FILES_BASE: Path = internal_catalog_path("frequency_ramping")


def get_path_to_ramping_data_file(
    mission: str,
    ramping_type: Literal["one-way", "three-way"],
    user_file: Path | None = None,
) -> Path:
    """Path to the frequency ramping file of a mission

    :param mission: Short name of the mission (e.g. mex)
    :param ramping_type: Type of link, one-way or three-way
    :param user_file: Ramping file given in the configuration file. If given, it is returned instead of the internal file of the mission
    :return: Path to the ramping file
    """

    if user_file is not None:
        return Path(user_file)

    match ramping_type:
        case "one-way":
            return FREQUENCY_RAMPING_FILES_BASE / f"ramp1w.{mission}"
        case "three-way":
            return FREQUENCY_RAMPING_FILES_BASE / f"ramp3w.{mission}"
        case _:
            log.error(f"Unknown ramping type: {ramping_type}")
            exit(1)
