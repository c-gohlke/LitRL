from scripts.common.get_args import get_args

if __name__ == "__main__":
    import os

    python_path, _ = get_args()
    os.system(f"{python_path} -m pylint litrl tests demo/backend scripts")
