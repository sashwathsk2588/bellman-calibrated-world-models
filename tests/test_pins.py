"""Final review I6: the tested dependency versions are pinned in one constraints file, which both the local
venv and the Docker image install against."""
import re
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = {"jax", "jaxlib", "flax", "optax", "mujoco", "dm_control"}


def _pins() -> dict[str, str]:
    pins = {}
    for line in (ROOT / "constraints.txt").read_text().splitlines():
        line = line.split("#")[0].strip()
        if line:
            name, version = line.split("==")
            pins[name.strip()] = version.strip()
    return pins


def test_constraints_pin_the_tested_versions_exactly():
    pins = _pins()
    assert REQUIRED <= set(pins)
    assert pins["jax"] == pins["jaxlib"]


def test_installed_versions_match_the_pins():
    """Fails if this environment (laptop venv or the image) drifted from constraints.txt."""
    for name, version in _pins().items():
        assert metadata.version(name) == version, name


def test_dockerfile_installs_the_pinned_jax_and_uses_the_constraints():
    docker = (ROOT / "docker" / "Dockerfile").read_text()
    assert f'"jax[cuda12]=={_pins()["jax"]}"' in docker
    assert "COPY constraints.txt" in docker
    assert len(re.findall(r"pip install[^\n]*-c /app/constraints\.txt", docker)) == 3  # every pip install
