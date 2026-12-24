from __future__ import annotations

from datetime import timedelta

import pytest
from pydantic.dataclasses import dataclass as pydantic_dataclass

from litrl.schema.instantiator import InstantiatorClass


@pydantic_dataclass(frozen=True)
class TimedeltaSchema(InstantiatorClass[timedelta]):
    _target_: str
    unknown_argument: int


def test_failed_instantiation_names_the_target_and_the_cause() -> None:
    schema = TimedeltaSchema(_target_="datetime.timedelta", unknown_argument=1)
    with pytest.raises(TypeError, match="datetime.timedelta") as error:
        schema.instantiate()
    assert "unknown_argument" in str(error.value)
    assert isinstance(error.value.__cause__, TypeError)
