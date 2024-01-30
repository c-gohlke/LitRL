import os

from loguru import logger


def run(command: str) -> None:
    logger.info(f"running: > {command}")
    exit_status = os.system(command)
    if exit_status != 0:
        raise ValueError(exit_status)
