import platform
import subprocess
import sys
from pathlib import Path

from setuptools import Distribution, setup
from setuptools.command.build_py import build_py


class Binary(Distribution):
    def has_ext_modules(self):
        return True


class Build(build_py):
    def run(self):
        if sys.platform != "darwin" or platform.machine() != "arm64":
            raise RuntimeError("MacFit requires Apple Silicon")
        super().run()
        subprocess.run(
            [
                "rustc",
                "--crate-type",
                "cdylib",
                "-C",
                "opt-level=3",
                "-Cstrip=symbols",
                f"--remap-path-prefix={Path.home()}=/builder",
                "-Clink-arg=-Wl,-install_name,@rpath/small.dylib",
                "src/macfit/small.rs",
                "-o",
                str(Path(self.build_lib) / "macfit/small.dylib"),
            ],
            check=True,
        )


setup(distclass=Binary, cmdclass={"build_py": Build})
