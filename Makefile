install-lint:
	pip install --upgrade pip
	pip install -e ".[torchrl,lint]"

install-test:
	pip install --upgrade pip
	pip install -e ".[torchrl,test]"

.venv:
	uv venv --python 3.13
	uv run pip install pip .
