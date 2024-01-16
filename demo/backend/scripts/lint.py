if __name__ == "__main__":
    import os

    os.system(".venv/bin/black src")
    os.system(".venv/bin/isort src")
    os.system("bash scripts/lint/mypy.sh")
    os.system(".venv/bin/ruff src --fix")
    os.system(".venv/bin/pylint --disable=C,W,R0903 src")
    os.system(".venv/bin/pytest src tests")