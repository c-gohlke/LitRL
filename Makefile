.venv:
	python -m venv .venv
	bash scripts/env_variables.sh
	.venv/bin/pip install --upgrade pip
	.venv/bin/pip install -r requirements.txt