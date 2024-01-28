from __future__ import annotations

from scripts.common.get_args import get_args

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
