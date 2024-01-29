import os

def run(command: str)->None:
    exit_status = os.system(command)
    if exit_status != 0:
        raise ValueError(exit_status)
