if __name__ == "__main__":  # noqa: INP001
    import os

    for python in ["python38", "python39", "python310", "python311"]:
        os.system(
            f".venv.{python}/bin/python3 -m"
            "pytest litrl tests --nbmake notebooks/example"
            " --junitxml=reports/junit/junit.xml --cov"
            " --cov-report=xml:reports/coverage/coverage.xml"
            " --cov-report=html:reports/coverage",
        )
