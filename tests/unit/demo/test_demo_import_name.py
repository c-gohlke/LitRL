import sys

import pytest


@pytest.mark.usefixtures("app")
def test_backend_is_imported_under_one_name() -> None:
    """The backend imports itself as `src.*`; a second name would give every module-level state twice."""
    assert "src.app" in sys.modules
    assert not [name for name in sys.modules if name.startswith("demo.backend")]
