source .env
.venv/bin/python3 -m twine upload --repository pypi dist/* --username __token__ --password "${PYPY_TOKEN}"