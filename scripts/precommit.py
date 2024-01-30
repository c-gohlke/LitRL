from scripts.common.run import run

if __name__ == "__main__":
    run("python -m scripts.lint.lint")
    run("python -m scripts.test.test_all_versions")
    run("bash scripts/notebooks/clean_outputs.sh")
    run("bash scripts/docs/build.sh")
    run("bash scripts/requirements_update.sh")
    run("markdownlint README.md")
