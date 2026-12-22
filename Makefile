install-lint:
	pip install --upgrade pip
	pip install -e ".[torchrl,lint]"

install-test:
	pip install --upgrade pip
	pip install -e ".[torchrl,test]"
