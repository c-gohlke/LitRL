from __future__ import annotations

import argparse


def get_args() -> tuple[str, bool]:
    parser = argparse.ArgumentParser()
    parser.add_argument("--python-version", default="python38")
    parser.add_argument("--pipeline", action="store_true")
    parser.add_argument("--no-pipeline", dest="pipeline", action="store_false")
    args = parser.parse_args()
    python_path = "python3" if args.python_version is None else f".venv.{args.python_version}/bin/python3"
    return python_path, args.pipeline
