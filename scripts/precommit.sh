bash scripts/lint/lint.sh
bash scripts/test/test.sh
genbadge tests -o reports/junit/junit-badge.svg
genbadge coverage -o reports/coverage/coverage-badge.svg
bash scripts/requirements_update.sh
bash scripts/docs/build.sh