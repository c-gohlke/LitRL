rm -rf dist
bash scripts/pypi/build.sh
bash scripts/pypi/twine_test.sh