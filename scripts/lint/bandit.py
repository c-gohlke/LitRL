from scripts.common.get_args import get_args
from scripts.common.run import run

if __name__ == "__main__":
    python_path, _ = get_args()

    run(f"{python_path} -m bandit litrl demo/backend -r")
    run(f"{python_path} -m bandit tests -r -s B101")  # skip assert
    run(f"{python_path} -m bandit scripts -r -s B605,B607") # skip shell commands
