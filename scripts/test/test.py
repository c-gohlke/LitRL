from __future__ import annotations

from scripts.common.get_args import get_args, get_python_path
from scripts.common.run import run


def test(python_version: str | None) -> None:
    python_path = get_python_path(python_version)
    run(
        f"{python_path} -m"
        " pytest litrl tests --nbmake notebooks/example"
        " --junitxml=reports/junit/junit.xml"
        f"--json-report --json-report-file reports/{python_version}.json"
        " --cov=litrl"
        " --cov-report=xml:reports/coverage/coverage.xml"
        " --cov-report=html:reports/coverage"
        " --cov-report=json:reports/coverage.json",
    )


if __name__ == "__main__":
    args = get_args()
    test(args.python_version)
