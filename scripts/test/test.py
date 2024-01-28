if __name__ == "__main__":
    import argparse
    import os

    parser = argparse.ArgumentParser()
    parser.add_argument("--python_version")
    args = parser.parse_args()

    if args.python_version is None:
        python_path = "python3"
    else:
        python_path = f".venv.{args.python_version}/bin/python3"

    os.system(
        f"{python_path} -m"
        "pytest litrl tests --nbmake notebooks/example"
        " --junitxml=reports/junit/junit.xml --cov"
        " --cov-report=xml:reports/coverage/coverage.xml"
        " --cov-report=html:reports/coverage",
    )
