.venv/bin/black lightning_rl
.venv/bin/isort lightning_rl
.venv/bin/mypy lightning_rl
.venv/bin/ruff lightning_rl --fix
.venv/bin/pylint --disable=C,W,R0903 lightning_rl