from scripts.common.run import run

if __name__ == "__main__":
    run("python -m scripts.lint.lint")
    run("python -m scripts.test.test")
    run("python -m scripts.test.test_colab")
    run("bash scripts/notebooks/clean_outputs.sh")
    run("markdownlint README.md")
