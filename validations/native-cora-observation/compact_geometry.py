"""Run the registered observer against the frozen compact-geometry inputs."""
from pathlib import Path
import runpy
import shutil
import tempfile

import hardware_entry


def main():
    family = Path(__file__).resolve().parent
    archive = family / "compact-geometry.tar.gz"
    with tempfile.TemporaryDirectory(prefix="cora-geometry-") as scratch:
        source = Path(scratch) / "source"
        hardware_entry.unpack(archive, source)
        if hardware_entry.sha(source / "hardware_entry.py") != hardware_entry.sha(family / "hardware_entry.py"):
            raise ValueError("observer entrypoint differs from registered source")
        shutil.copyfile(archive, source / "package.tar.gz")
        runpy.run_path(str(source / "hardware_entry.py"), run_name="__main__")


if __name__ == "__main__":
    main()
