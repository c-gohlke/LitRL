from scripts.common.get_args import get_args, get_python_path
from scripts.common.run import run

if __name__ == "__main__":
    args = get_args()
    python_path = get_python_path(args.python_version)
    command = f"{python_path} -m ruff litrl tests demo/backend scripts"
    if not args.pipeline:
        command += " --fix"

    run(command)
