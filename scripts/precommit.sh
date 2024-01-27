python scripts/lint/lint.py
python scripts/test/test.py
genbadge tests -o docs/badges/junit-badge.svg
genbadge coverage -o docs/badges/coverage-badge.svg
bash scripts/notebooks/clean_outputs.sh
bash scripts/docs/build.sh
bash scripts/requirements_update.sh
markdownlint README.md