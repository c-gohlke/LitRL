import argparse

from litrl.common.config import get_config
from litrl.train import train


def main() -> None:
    """Enter the project."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="name of a YAML file in litrl/config")
    parser.add_argument("overrides", nargs="*", help="values to change, as a.b=value")
    args = parser.parse_args()
    train(get_config(args.config, args.overrides))


if __name__ == "__main__":
    main()
