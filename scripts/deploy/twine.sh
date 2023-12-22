echo "${TEST_PYPY_TOKEN}"
python3 -m twine upload --repository testpypi dist/* --username __token__ --password "${TEST_PYPY_TOKEN}"