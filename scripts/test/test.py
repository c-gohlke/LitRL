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


if __name__ == "__main__":
    import os

    python_path, _ = get_args()
    os.system(
        f"{python_path} -m"
        "pytest litrl tests --nbmake notebooks/example"
        " --junitxml=reports/junit/junit.xml --cov"
        " --cov-report=xml:reports/coverage/coverage.xml"
        " --cov-report=html:reports/coverage"
        " --cov-report=json:reports/coverage.json",
    )
