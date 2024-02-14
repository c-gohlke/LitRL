from __future__ import annotations

from scripts.common.get_args import get_args, get_python_path
from scripts.common.run import run


def test(python_version: str | None) -> None:
    python_path = get_python_path(python_version)
    run(f"{python_path} -m pytest tests --nbmake notebooks/example --cov=litrl")


if __name__ == "__main__":
    args = get_args()
    test(args.python_version)
