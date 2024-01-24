install-lint:
	pip install --upgrade pip
	bash scripts/install_torchrl.sh
	pip install -e ".[lint]"

install-test:
	brew install swig
	pip install --upgrade pip
	bash scripts/install_torchrl.sh
	pip install -e ".[test]"