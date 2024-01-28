if __name__ == "__main__":
    import argparse
    import os

    parser = argparse.ArgumentParser()
    parser.add_argument("--python_version")
    args = parser.parse_args()

    python_path = "python3" if args.python_version is None else f".venv.{args.python_version}/bin/python3"

    os.system(
        f"{python_path} -m"
        "pytest litrl tests --nbmake notebooks/example"
        " --junitxml=reports/junit/junit.xml --cov"
        " --cov-report=xml:reports/coverage/coverage.xml"
        " --cov-report=html:reports/coverage",
    )
