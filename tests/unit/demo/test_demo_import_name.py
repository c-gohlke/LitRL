import sys

from tests.fixtures.demo.fastapi import FastapiFixtures


def test_backend_is_imported_under_one_name() -> None:
    """The backend imports itself as `src.*`; a second name would give every module-level state twice."""
    assert FastapiFixtures is not None  # the fixtures import the backend
    assert "src.app" in sys.modules
    assert not [name for name in sys.modules if name.startswith("demo.backend")]
