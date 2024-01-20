bash scripts/lint/lint.sh
bash scripts/test/test.sh
genbadge tests -o badges/junit-badge.svg
genbadge coverage -o badges/coverage-badge.svg
bash scripts/docs/build.sh
bash scripts/requirements_update.sh