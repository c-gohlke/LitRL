from scripts.common.get_args import get_args, get_python_path

if __name__ == "__main__":
    import os

    args = get_args()
    python_path = get_python_path(args.python_version)
    command = f"{python_path} -m pylint litrl tests demo/backend scripts"
    exit_status = os.system(command)
    if exit_status != 0:
        raise ValueError(exit_status)
