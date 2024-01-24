# noqa: INP001
TENSORDICT_VERSION = "0.2.1"
TORCHRL_VERSION = "0.2.1"

if __name__ == "__main__":
    import os

    for python in ["python38", "python39", "python310", "python311"]:
        os.system(f".venv.{python}/bin/pip install --upgrade pip")
        versions = os.popen(f".venv.{python}/bin/pip index versions tensordict").read()
        if TENSORDICT_VERSION in versions:
            os.system(f".venv.{python}/bin/pip install tensordict=={TENSORDICT_VERSION}")
        else:
            os.system(
                f".venv.{python}/bin/pip install 'tensordict @ git+https://github.com/pytorch/tensordict.git@c3caa7612275306ce72697a82d5252681ddae0ab'",
            )

        versions = os.popen(f".venv.{python}/bin/pip index versions torchrl").read()
        if TORCHRL_VERSION in versions:
            os.system(f".venv.{python}/bin/pip install torchrl=={TORCHRL_VERSION}")
        else:
            os.system(
                f".venv.{python}/bin/pip install 'torchrl @ git+https://github.com/pytorch/rl.git@1bb192e0f3ad9e7b8c6fa769bfa3bb9d82ca4f29'",
            )

        os.system(f".venv.{python}/bin/pip install -e '.[dev]'")
