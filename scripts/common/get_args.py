from __future__ import annotations

import argparse


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--python-version")
    parser.add_argument("--pipeline", action="store_true")
    parser.add_argument("--no-pipeline", dest="pipeline", action="store_false")
    return parser.parse_args()


def get_python_path(python_version: str | None) -> str:
    return "python" if python_version is None else f".venv.{python_version}/bin/python"
