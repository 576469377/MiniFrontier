# Contributing

MiniFrontier scales language and multimodal architectures down to models an individual can build, train and evaluate. Start with the [code map](../docs/architecture.md) or run the [CPU example](../README.md#快速开始).

## Making a change

- Put architecture-specific computation in `minifrontier/models/<model>/`. Shared data, training, inference and evaluation code lives in the corresponding package.
- For a source-derived change, identify the upstream revision and keep its license and attribution. Where possible, compare outputs and gradients against that revision.
- For a training result, give the model configuration, evaluation split, metric and sample count. Keep weights, raw datasets and runtime logs in your local `outputs/` or data directory. The [experiment pages](../docs/experiments.md) show what a reader needs to reproduce a comparison.
- For a guide, run the example from a clean checkout and show what the reader can inspect afterward.

## Checks

```bash
uv sync --locked --extra dev --extra monitoring --extra data
uv run ruff check .
uv run ruff format --check .
uv run mypy minifrontier scripts --ignore-missing-imports
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 uv run pytest -q -m 'not cuda'
uv run python -m build --no-isolation
uv run twine check dist/*
```

Original contributions use Apache-2.0. Source-derived changes retain their upstream terms. [Third-party notices](../THIRD_PARTY_NOTICES.md)
