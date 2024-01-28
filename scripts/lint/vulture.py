if __name__ == "__main__":
    import argparse
    import os

    parser = argparse.ArgumentParser()
    parser.add_argument("--version", default="python38")
    args = parser.parse_args()
    os.system(f".venv.{args.version}/bin/python -m vulture litrl demo/backend scripts tests .vultureignore")
