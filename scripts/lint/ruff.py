from scripts.common.get_args import get_args

if __name__ == "__main__":
    import os

    python_path, pipeline = get_args()

    command = f"{python_path} -m ruff litrl tests demo/backend scripts"
    if pipeline:
        command += " --check"
    else:
        command += " --fix"

    os.system(command)
    exit_status = os.system(command)
    if exit_status != 0:
        raise ValueError(exit_status)