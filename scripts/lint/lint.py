if __name__ == "__main__":
    import os

    os.system("python scripts/lint/black.py")
    os.system("python scripts/lint/mypy.py")
    os.system("python scripts/lint/ruff.py")
    os.system("python scripts/lint/pylint.py")
    os.system("python scripts/lint/vulture.py")
    os.system("python scripts/lint/bandit.py")
