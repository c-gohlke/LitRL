rm -rf dist
bash scripts/deploy/build.sh
bash scripts/deploy/twine_test.sh