from scripts.common.run import run

if __name__ == "__main__":
    run("python -m scripts.lint.black")
    run("python -m scripts.lint.mypy")
    run("python -m scripts.lint.ruff")
    run("python -m scripts.lint.pylint")
    run("python -m scripts.lint.vulture")
    run("python -m scripts.lint.bandit")
