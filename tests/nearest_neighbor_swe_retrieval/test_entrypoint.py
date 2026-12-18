"""The HyP3 entry point (python -m hyp3_snow), which only exists once the package is installed."""
import subprocess
import sys
from importlib.metadata import entry_points

import pytest

INSTALLED = bool(entry_points(group="hyp3", name="nearest_neighbor_swe_retrieval"))


@pytest.mark.skipif(not INSTALLED, reason="hyp3_snow is not installed")
def test_help_reaches_the_retrieval():
    command = [sys.executable, "-m", "hyp3_snow", "++process", "nearest_neighbor_swe_retrieval", "-h"]
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode == 0
    assert "granule" in result.stdout
