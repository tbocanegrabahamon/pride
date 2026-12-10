import yaml
from pathlib import Path
from typing import Any
from importlib import resources
from ..logger import log


class Setup:
    """Delay calculation setup

    :param config_file: Path to configuration file
    """

    def __init__(self, config_file: str) -> None:

        with open(config_file) as f:
            config = yaml.safe_load(f)

        # Paths to internal and external files
        external = Path().home() / ".pride"

        # Internal configuration
        with resources.open_text("pride.data", "config.yaml") as buffer:
            internal_config = yaml.safe_load(buffer)
        self.catalogues: dict[str, Any] = internal_config["Catalogues"]
        self.internal: dict[str, Any] = internal_config["Configuration"]

        # User configuration
        self.general: dict[str, Any] = config["Experiment"]

        self.resources: dict[str, Path] = config["Resources"]
        for key, val in self.resources.items():
            self.resources[key] = external / val

        self.displacements: dict[str, bool] = config["Displacements"]

        self.delays: dict[str, dict[str, Any]] = config["Delays"]
        for delay in self.delays.values():
            delay["data"] = external / delay["data"]

        # Doppler predictions [Optional section]
        self.doppler: dict[str, Any] = config.get("Doppler", {})
        self.doppler.setdefault("calculate", False)

        # User-provided frequency ramping file [Optional]. A relative path is
        # taken relative to the directory of the configuration file
        ramping_file = self.doppler.get("ramping_file")
        if ramping_file is not None:
            ramping_path = Path(ramping_file).expanduser()
            if not ramping_path.is_absolute():
                ramping_path = Path(config_file).resolve().parent / ramping_path
            if not ramping_path.is_file():
                log.error(
                    "Failed to load configuration: Ramping file "
                    f"{ramping_path} not found"
                )
                exit(1)
            self.doppler["ramping_file"] = ramping_path

        # User-provided SPICE kernels for ground stations [Optional], loaded
        # after the metakernel (e.g. a newer estrack/earthstns kernel). A
        # relative path is taken relative to the directory of the config file
        kernels: list[Path] = []
        for kernel in self.doppler.get("station_kernels", []) or []:
            kernel_path = Path(kernel).expanduser()
            if not kernel_path.is_absolute():
                kernel_path = Path(config_file).resolve().parent / kernel_path
            if not kernel_path.is_file():
                log.error(
                    "Failed to load configuration: Station kernel "
                    f"{kernel_path} not found"
                )
                exit(1)
            kernels.append(kernel_path)
        self.doppler["station_kernels"] = kernels

        # UVW projections [Optional section]
        self.uvw: dict[str, Any] = config.get("UVW", {})
        self.uvw.setdefault("calculate", False)
        self.uvw.setdefault("method", "numerical")

        return None
