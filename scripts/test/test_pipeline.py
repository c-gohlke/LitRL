from __future__ import annotations

if __name__ == "__main__":
    import sys

    import pytest

    # Propagate the pytest exit code, otherwise CI reports success when tests fail.
    # 4 workers: the cores of a GitHub runner.
    sys.exit(pytest.main(["tests", "--cov=litrl", "--cov-report=xml", "--numprocesses=4", "--durations=30"]))
