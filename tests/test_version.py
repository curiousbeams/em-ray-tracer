import tomllib
from pathlib import Path

import em_ray_tracer


def test_version_matches_pyproject():
    pyproject = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text())
    assert em_ray_tracer.__version__ == pyproject["project"]["version"]
