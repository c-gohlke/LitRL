uv run python scripts/huggingface/deploy_backend.py
npm ci --prefix demo/frontend
npm run build --prefix demo/frontend
uv run python scripts/huggingface/deploy_frontend.py
uv run python scripts/huggingface/deploy_model_card.py
