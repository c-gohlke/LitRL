from scripts.common.get_args import get_args

if __name__ == "__main__":
    import os

    python_path, _ = get_args()
    command = f"{python_path} -m pylint litrl tests demo/backend scripts"
    exit_status = os.system(command)
    if exit_status != 0:
        raise ValueError(exit_status)