install-lint:
	uv sync --locked --extra lint

install-test:
	uv sync --locked --extra test

install-dev:
	uv sync --locked --extra dev
