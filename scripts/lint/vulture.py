from scripts.common.get_args import get_args

if __name__ == "__main__":
    import os

    python_path, _ = get_args()

    os.system(f"{python_path} -m vulture litrl demo/backend scripts tests .vultureignore")
