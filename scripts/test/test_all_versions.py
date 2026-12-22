from scripts.common.run import run
from scripts.test.test import test

if __name__ == "__main__":
    for python_version in ["python313"]:
        test(python_version)

    run(".venv.colab/bin/python -m pytest --nbmake notebooks/colab")
