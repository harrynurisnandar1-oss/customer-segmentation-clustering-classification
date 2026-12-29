# Contributing

Thanks for your interest! This guide covers local setup, the checks every change should pass, and the
conventions the codebase follows.

## Development setup

Python 3.10+ is supported. The bundled models were trained on Python 3.14 with scikit-learn 1.9.1.

```bash
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt    # runtime + pytest, ruff, jupyter, seaborn, yellowbrick
pip install -e .                       # installs the `segmentation` package from src/
```

The editable install is required: the saved models contain the custom `IQRClipper` transformer, so
`segmentation` must be importable to load them.

With `make` available, the common tasks are shortcuts:

| Command | Does |
|---|---|
| `make install` | Install dev requirements and the package |
| `make train` | `python -m segmentation.pipeline` (v2, ~1 min) |
| `make baseline` | `python -m segmentation.pipeline --baseline` (reproduce v1) |
| `make predict` | Score `data/sample_customers.csv` |
| `make test` | `pytest` |
| `make lint` | `ruff check src tests` |

## Checks before opening a pull request

```bash
pytest                 # all tests must pass (synthetic data, no network)
ruff check src tests   # lint; config lives in pyproject.toml (line length 100)
```

If your change affects the pipeline output, also:

```bash
python -m segmentation.pipeline              # regenerate models/, data/processed/, reports/
python -m segmentation.pipeline --baseline   # must still print k = 4, silhouette = 0.441
```

Commit the regenerated `reports/metrics.json`, `reports/segment_profiles.csv` and figures together with
the code change. Update any numbers quoted in `README.md`, `docs/METHODOLOGY.md` and
`docs/MODEL_CARD.md`.

## Notebooks

The notebooks in `notebooks/` record the original v1 analysis. They are exploratory, not part of the
pipeline.

- Run them from inside `notebooks/` (they use relative paths such as `../data/raw/...`).
- Notebook 02 reads the CSV that notebook 01 exports, so run 01 first.
- Commit notebooks **executed top to bottom**, so outputs match the code:

  ```bash
  cd notebooks
  jupyter nbconvert --to notebook --execute --inplace 01_customer_clustering.ipynb
  jupyter nbconvert --to notebook --execute --inplace 02_segment_classification.ipynb
  ```
- If you edit a notebook in VS Code or Jupyter while it is also being changed on disk, reload it before
  saving so you don't overwrite the newer version.
- Reusable logic belongs in `src/segmentation/` with tests, not in notebook cells.

## Code conventions

- **Layout:** library code in `src/segmentation/`, one module per concern (`data`, `features`,
  `clustering`, `classification`, `plots`, `pipeline`, `predict`). Constants and paths go in `config.py`;
  don't hard-code them elsewhere.
- **Style:** type hints on public functions, a docstring that says *what and why*, and `ruff` clean.
  `X`/`X_train` capital names are allowed (ML convention).
- **scikit-learn first:** express preprocessing as transformers inside a `Pipeline`, so whatever is
  fitted on training data is saved with the model (no train/serve skew).
- **Reproducibility:** use `config.RANDOM_STATE` for every random component.
- **Model selection:** select on cross-validated training scores. Never tune or choose on the test set.
- **Tests:** add or extend a test in `tests/` for every behaviour change. Use the synthetic `raw_df`
  fixture in `tests/conftest.py`, not the real dataset, so tests stay fast and offline.

## Commit messages

Use the imperative mood with a short summary line (≤ 72 characters), optionally prefixed with a type:

```
feat: add GMM as an alternative clustering backend
fix: reject non-numeric values in predict input
docs: update model card metrics after retraining
```

## Reporting issues

Open a GitHub issue with what you ran, what you expected, what happened, and your Python and
scikit-learn versions (`python -c "import sklearn; print(sklearn.__version__)"`).
