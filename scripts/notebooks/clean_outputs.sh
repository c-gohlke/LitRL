# Remove the stored outputs and execution counts from every notebook.
uv run --no-project --with nbconvert jupyter-nbconvert --clear-output --inplace notebooks/*/*.ipynb
