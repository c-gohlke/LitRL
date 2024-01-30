from scripts.common.get_args import get_args, get_python_path
from scripts.common.run import run

if __name__ == "__main__":
    args = get_args()
    python_path = get_python_path(args.python_version)
    run(f"{python_path} -m bandit litrl demo/backend -r")
    run(f"{python_path} -m bandit tests -r -s B101")  # skip assert
    run(f"{python_path} -m bandit scripts -r -s B605,B607")  # skip shell commands
