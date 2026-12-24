import subprocess
import sys


def test_importing_litrl_does_not_import_stable_baselines3() -> None:
    """stable-baselines3 is only needed to build Atari environments and takes seconds to import."""
    code = "import sys, litrl; print('stable_baselines3' in sys.modules)"
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert result.stdout.strip() == "False"
