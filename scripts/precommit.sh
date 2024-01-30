python -m scripts.lint.lint
python -m scripts.test.test_all_versions
bash scripts/notebooks/clean_outputs.sh
bash scripts/docs/build.sh
bash scripts/requirements_update.sh
markdownlint README.md