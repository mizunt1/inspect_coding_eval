# Shared pytest setup for the tests in this folder.

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

# stage_2/ (the folder holding write_code_agent.py). Added to the import path so
# tests can `import write_code_agent`, as Inspect does when it loads the task file.
STAGE2_DIR = Path(__file__).resolve().parent.parent
if str(STAGE2_DIR) not in sys.path:
    sys.path.insert(0, str(STAGE2_DIR))


def docker_available() -> bool:
    """True if the docker command exists and can reach the Docker daemon."""
    if shutil.which("docker") is None:
        return False
    result = subprocess.run(["docker", "info"], capture_output=True)
    return result.returncode == 0


# Marker for tests that need Docker: they are skipped (with this reason)
# when Docker isn't usable, instead of failing.
requires_docker = pytest.mark.skipif(
    not docker_available(),
    reason="Docker is not available (is it installed and running, and are you in the docker group?)",
)


@pytest.fixture
def stage2_dir() -> Path:
    """Path to stage_2/."""
    return STAGE2_DIR
