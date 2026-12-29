# Bank Customer Segmentation: K-Means Clustering + Segment Classification

![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-F7931E?logo=scikitlearn&logoColor=white)
![Tests](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-green)

This project segments bank customers by their transaction behaviour using **unsupervised learning** (K-Means), then trains a
**supervised classifier** that puts new customers into a segment straight away. It is packaged as a
reproducible Python pipeline with tests, a prediction CLI, versioned artifacts, a
[methodology write-up](docs/METHODOLOGY.md) and a [model card](docs/MODEL_CARD.md).

> **TL;DR.** 2,135 cleaned customer-transaction records. **5 behavioural segments** (silhouette 0.258), each with a clear
> profile, such as *Affluent Savers* (2× the average balance, 67% doctors) or *Young Customers*
> (avg. age 26, 75% students). The deployed segment classifier (Logistic Regression) gets **0.984 test F1**.
> The project also documents how a data-leakage-style flaw in the first version was found and fixed:
> that version reported a silhouette of 0.441 and 100% accuracy for the wrong reasons.

---

## Contents
- [Business problem](#business-problem)
- [Results](#results)
- [From v1 to v2: finding the flaw](#from-v1-to-v2-finding-the-flaw)
- [Pipeline](#pipeline)
- [Quickstart](#quickstart)
- [Project structure](#project-structure)
- [Tech stack](#tech-stack)
- [Documentation](#documentation)
- [Dataset & acknowledgements](#dataset--acknowledgements)

## Business problem

A bank wants to tailor products and channels to different kinds of customers, but it has no labels, only
transaction logs. The goals are to:

1. **Discover** natural customer groups from behaviour (amount, balance, age, session duration).
2. **Describe** each group in business terms so marketing can act on it.
3. **Operationalise** the segmentation: give any new customer a segment with a lightweight model.

## Results

### Customer segments (v2)

| # | Segment | Records | Avg amount | Avg balance | Avg age | Avg session | Dominant profile |
|---|---|---:|---:|---:|---:|---:|---|
| 0 | **High-Value Spenders** | 314 (14.7%) | **$846** | $4,226 | 43 | 120 s | mixed occupations |
| 1 | **Long-Session Users** | 306 (14.3%) | $214 | $5,321 | 45 | **238 s** | Engineers (32%) |
| 2 | **Young Customers** | 532 (24.9%) | $197 | $1,657 | **26** | 99 s | Students (75%) |
| 3 | **Affluent Savers** | 432 (20.2%) | $226 | **$10,462** | 45 | 99 s | Doctors (67%) |
| 4 | **Senior Customers** | 551 (25.8%) | $187 | $4,571 | **62** | 92 s | Retired (65%) |

Segment means are in original units ([`reports/segment_profiles.csv`](reports/segment_profiles.csv)).
Occupation was **not** used for clustering, so its strong alignment with segments 2–4 is independent
evidence that the segments are meaningful. Each record is one transaction with the customer's attributes
at that time: the dataset has no stable customer key, so segments describe customer-transaction profiles
(see [Limitations](docs/METHODOLOGY.md#8-limitations--next-steps)).

<p align="center">
  <img src="reports/figures/segment_profiles.png" width="720" alt="Heatmap of segment centroids in standard deviations from the mean">
</p>

**Possible actions per segment**

| Segment | Suggested action |
|---|---|
| High-Value Spenders | Premium/cashback cards, higher limits, fraud monitoring on large tickets |
| Long-Session Users | UX friction review; assisted or simplified flows |
| Young Customers | Digital-first onboarding, starter savings, student products |
| Affluent Savers | Wealth management, deposits and investment products |
| Senior Customers | Branch-priority service, retirement and insurance products |

### Choosing k

k is chosen automatically by the **silhouette score** over k = 2…10 (peak at k = 5). The elbow curve has
no sharp knee, so it is shown only for reference. A silhouette of about 0.25 means the segments are
distinct on average but overlap at the edges, which is typical for behavioural data. More detail is in
[Methodology §3](docs/METHODOLOGY.md#3-choosing-k).

<p align="center">
  <img src="reports/figures/k_selection.png" width="760" alt="Silhouette and inertia by number of clusters">
  <br>
  <img src="reports/figures/segments_pca.png" width="760" alt="Customers in PCA space coloured by segment">
</p>

### Segment classifier

The classifiers learn to predict the K-Means segment from the four raw behavioural features. Each model
is a full scikit-learn `Pipeline` (IQR clipping, then scaling, then the classifier), so the preprocessing
fitted on the training data travels with the model. The deployed model is chosen by **5-fold CV F1 on
the training set**, never by its test score.

| Model | CV F1 (train) | Test accuracy | Test F1 |
|---|---:|---:|---:|
| Decision Tree | 0.934 | 0.956 | 0.956 |
| Random Forest | 0.960 | 0.963 | 0.963 |
| Random Forest (GridSearchCV, 81 configs × 5 folds) | 0.961 | 0.953 | 0.953 |
| **Logistic Regression** ✅ selected | **0.987** | **0.984** | **0.984** |

Logistic Regression wins for a structural reason: K-Means assigns each point to its nearest centroid,
which produces **linear** boundaries in the scaled feature space, exactly what a linear model represents.
The tree models have to approximate those diagonal boundaries with axis-aligned splits. Because the labels
come from K-Means, these scores measure how faithfully the classifier reproduces the segmentation, not
accuracy against ground truth ([model card](docs/MODEL_CARD.md)).

<p align="center">
  <img src="reports/figures/model_comparison.png" width="720" alt="Cross-validated and test F1 by classifier">
</p>

## From v1 to v2: finding the flaw

The project started as a course submission (the notebooks in [`notebooks/`](notebooks)). That version
reported strong-looking numbers: **k = 4, silhouette 0.441, and 100% accuracy for every classifier.**
Auditing it showed why:

- Categorical columns were **label-encoded but not scaled**, while numeric columns were standardised.
  `Location` (43 cities, so integer codes 0–42, σ ≈ 12) therefore dominated the Euclidean distance.
- K-Means simply cut that one column into four ranges:

  | v1 cluster | Location codes | Avg amount | Avg balance |
  |---|---|---:|---:|
  | 1 | 0–10 | $279 | $5,004 |
  | 2 | 11–21 | $289 | $5,211 |
  | 0 | 22–32 | $284 | $5,014 |
  | 3 | 33–42 | $291 | $5,145 |

  Customer behaviour was virtually identical across clusters, and the "Student/ATM vs Doctor/Branch"
  insight was a mode leading by a few rows.
  <p align="center"><img src="reports/figures/notebook_v1/clusters_pca.png" width="620" alt="v1 clusters in PCA space form vertical bands along the Location code"></p>

  In PCA space, the v1 clusters show up as vertical bands: PC 1 is almost entirely the `Location` code.
- Every classifier scored 1.0 because the labels are just location-code ranges. In notebook 02, the
  Decision Tree puts **100% of its feature importance on `Location`** and needs only depth 2 (4 leaves).
- `LoginAttempts` became a constant after IQR capping, so it carried no information.

**v2 fixes:** cluster only on scaled behavioural features, drop the constant and high-cardinality noise
columns, choose k by silhouette, select the classifier by cross-validation, and keep the fitted
preprocessing inside the saved model.

The full analysis is in [Methodology §5](docs/METHODOLOGY.md#5-the-v1-location-artifact). The original
result can still be reproduced exactly:

```bash
python -m segmentation.pipeline --baseline   # -> k = 4, silhouette = 0.441, prints Location ranges
```

## Pipeline

```mermaid
flowchart LR
    A[Raw CSV<br/>2,537 rows] --> B[Clean<br/>dropna, dedupe,<br/>drop IDs]
    B --> C[Features<br/>IQR clip + StandardScaler<br/>4 behavioural cols]
    C --> D[K-Means<br/>k by silhouette]
    D --> E[Segment labels<br/>+ auto naming]
    E --> F[Classifiers<br/>DT / RF / LR + GridSearch]
    F --> G[Select by CV F1]
    G --> H[(segment_classifier.joblib)]
    H --> I[predict CLI]
```

## Quickstart

```bash
git clone https://github.com/harrynurisnandar1-oss/customer-segmentation-clustering-classification.git && cd customer-segmentation-clustering-classification
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt && pip install -e .

# Train the v2 pipeline (~1 min): writes models/, data/processed/, reports/
python -m segmentation.pipeline
python -m segmentation.pipeline --skip-tuning --no-figures   # fast run
python -m segmentation.pipeline --k 4                        # force k

# Assign new customers to segments
python -m segmentation.predict --input data/sample_customers.csv --output scored.csv
```

```text
Segment  SegmentName
0        High-Value Spenders    1
1        Long-Session Users     1
2        Young Customers        1
3        Affluent Savers        1
4        Senior Customers       1
```

Use it from Python:

```python
import pandas as pd
from segmentation.predict import load_bundle, predict_segments

bundle = load_bundle("models/segment_classifier.joblib")
customers = pd.DataFrame([{"TransactionAmount": 240, "AccountBalance": 11800,
                           "CustomerAge": 48, "TransactionDuration": 95}])
predict_segments(customers, bundle)[["Segment", "SegmentName"]]   # -> 3, Affluent Savers
```

Re-run the exploratory notebooks (v1 analysis, executed top to bottom from `notebooks/`):

```bash
pip install -r requirements-dev.txt
cd notebooks
jupyter nbconvert --to notebook --execute --inplace 01_customer_clustering.ipynb
jupyter nbconvert --to notebook --execute --inplace 02_segment_classification.ipynb   # needs 01's export
```

Run the tests (synthetic data, no network needed):

```bash
pytest          # 15 tests: cleaning, features, clustering, classifiers, end-to-end pipeline, CLI contract
```

## Project structure

```
├── docs/
│   ├── METHODOLOGY.md                 # detailed technical write-up
│   └── MODEL_CARD.md                  # intended use, metrics, limitations of the classifier
├── data/
│   ├── raw/bank_transactions.csv      # source data (+ data dictionary README)
│   ├── processed/                     # segments.csv (v2), baseline + notebook_v1 exports
│   └── sample_customers.csv           # example input for the predict CLI
├── models/
│   ├── segmenter.joblib               # preprocessing + K-Means pipeline
│   ├── segment_classifier.joblib      # selected classifier bundle (model, features, names)
│   ├── baseline/                      # reproduction of the v1 result
│   └── notebook_v1/                   # artifacts saved by the original notebooks
├── notebooks/
│   ├── 01_customer_clustering.ipynb   # EDA, preprocessing, K-Means, interpretation (v1)
│   └── 02_segment_classification.ipynb# classifiers on v1 labels + feature-importance finding
├── reports/
│   ├── metrics.json, metrics_baseline.json, segment_profiles.csv
│   └── figures/                       # all charts used in this README
├── src/segmentation/
│   ├── config.py          # paths, feature groups, seeds, hyperparameter grid
│   ├── data.py            # load + clean
│   ├── features.py        # IQR clipping (as a fitted transformer), age bins, preprocessors
│   ├── clustering.py      # k scan, elbow, K-Means, PCA, segment profiling & naming
│   ├── classification.py  # model zoo, CV selection, grid search, metrics
│   ├── plots.py           # report figures
│   ├── pipeline.py        # training CLI (v2 + --baseline)
│   └── predict.py         # inference CLI
├── tests/                 # pytest suite
├── CONTRIBUTING.md        # dev setup, tests, conventions
├── pyproject.toml · requirements.txt · requirements-dev.txt · Makefile · LICENSE
```

## Tech stack

**Python** · **pandas** · **NumPy** · **scikit-learn** (KMeans, PCA, Pipeline, ColumnTransformer,
GridSearchCV, DecisionTree, RandomForest, LogisticRegression) · **Matplotlib** · **joblib** · **pytest** ·
Jupyter, Seaborn and Yellowbrick (notebooks only).

## Documentation

| Document | What it covers |
|---|---|
| [docs/METHODOLOGY.md](docs/METHODOLOGY.md) | Cleaning, feature choices, k selection, segment naming, the v1 artifact, classifier design, limitations |
| [docs/MODEL_CARD.md](docs/MODEL_CARD.md) | Intended use, input contract, metrics, caveats and ethical considerations of the segment classifier |
| [data/raw/README.md](data/raw/README.md) | Data dictionary and source |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Development setup, tests, linting, notebooks, conventions |

## Dataset & acknowledgements

- Data: a version of the Kaggle
  [Bank Transaction Dataset for Fraud Detection](https://www.kaggle.com/datasets/valakhorasani/bank-transaction-dataset-for-fraud-detection),
  modified by **Dicoding Indonesia** for teaching (missing values and duplicates were added). See
  [`data/raw/README.md`](data/raw/README.md) for the data dictionary.
- The project began as the final submission for Dicoding's *Belajar Machine Learning untuk Pemula*
  course and was then refactored, audited and extended into the v2 pipeline.

## Author

**Harry Nur Isnandar**. Feedback and questions are welcome via GitHub issues.

Licensed under the [MIT License](LICENSE).
