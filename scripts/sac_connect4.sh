export HYDRA_FULL_ERROR=1
.venv/bin/python -m lightning_rl model=sac env=connect_four model.cfg.target_entropy=-7