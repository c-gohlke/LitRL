import sys

from litrl.common.config import get_config_from_args
from litrl.train import train


def main() -> None:
    """Enter the project."""
    train(get_config_from_args(sys.argv[1:]))


if __name__ == "__main__":
    main()
