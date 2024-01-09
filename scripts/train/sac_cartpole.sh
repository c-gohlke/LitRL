export HYDRA_FULL_ERROR=1
for seed in {1..5}
do
    .venv/bin/python -m litrl model=sac env=cartpole trainer.max_epochs=250 model.cfg.seed=$seed
done