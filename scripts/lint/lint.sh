# TODO assert python -V == 3.8
bash scripts/lint/black.sh
bash scripts/lint/mypy.sh
bash scripts/lint/ruff.sh
bash scripts/lint/pylint.sh
bash scripts/lint/vulture.sh
echo "Done"