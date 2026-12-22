install-lint:
	pip install --upgrade pip
	bash scripts/install_torchrl.sh
	pip install -e ".[lint]"

install-test:
	pip install --upgrade pip
	bash scripts/install_torchrl.sh
	pip install -e ".[test]"

.venv:
	uv venv --python 3.13
	uv run pip install pip .