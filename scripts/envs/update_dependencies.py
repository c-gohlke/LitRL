if __name__ == "__main__":
    import os

    # One uv-managed environment per supported interpreter, used by `--python-version` in the lint/test scripts.
    for python, version in {"python313": "3.13"}.items():
        os.system(f"uv venv .venv.{python} --python {version}")  # nosec B605
        os.system(f"uv pip install --python .venv.{python} -e '.[dev]'")  # nosec B605
