python scripts/lint/lint.py
python scripts/test/test.py --python_version python38
python scripts/test/test.py --python_version python39
python scripts/test/test.py --python_version python310
python scripts/test/test.py --python_version python311
genbadge tests -o docs/badges/junit-badge.svg
genbadge coverage -o docs/badges/coverage-badge.svg
bash scripts/notebooks/clean_outputs.sh
bash scripts/docs/build.sh
bash scripts/requirements_update.sh
markdownlint README.md