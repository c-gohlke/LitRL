rm -rf dist  # TODO don't delete, just upload the newest version
bash scripts/deploy/build.sh
bash scripts/deploy/twine.sh