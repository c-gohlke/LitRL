export HYDRA_FULL_ERROR=1
.venv/bin/python -m lightning_rl model=masac env=connect_four model.cfg.target_entropy=-7 trainer.max_epochs=5 model.cfg.warm_start_steps=100 load=Null