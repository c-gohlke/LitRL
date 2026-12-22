source .env
uv publish --publish-url https://test.pypi.org/legacy/ --token "${TEST_PYPY_TOKEN}"
