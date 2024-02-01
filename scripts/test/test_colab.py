from __future__ import annotations

from scripts.common.run import run

if __name__ == "__main__":
    run(
        ".venv.colab -m pytest --nbmake notebooks/colab",
    )
