from scripts.common.run import run
from scripts.test.test import test

if __name__ == "__main__":
    for python_version in ["python38", "python39", "python310", "python311"]:
        test(python_version)

    run(".venv.colab/bin/python -m pytest --nbmake notebooks/colab")
