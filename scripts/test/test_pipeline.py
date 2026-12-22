from __future__ import annotations

if __name__ == "__main__":
    import sys

    import pytest

    # Propagate the pytest exit code, otherwise CI reports success when tests fail.
    sys.exit(pytest.main(["tests", "--cov=litrl", "--cov-report=xml"]))
