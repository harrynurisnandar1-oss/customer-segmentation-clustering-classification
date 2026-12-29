# Methodology

This document explains how the v2 segmentation pipeline works and why each decision was made. It also
covers how the flaw in the original v1 analysis was found. Every number here comes from
[`reports/metrics.json`](../reports/metrics.json) and
[`reports/metrics_baseline.json`](../reports/metrics_baseline.json), produced by
`python -m segmentation.pipeline` and `python -m segmentation.pipeline --baseline`.

**Contents**
1. [Data & cleaning](#1-data--cleaning)
2. [Feature selection](#2-feature-selection)
3. [Choosing k](#3-choosing-k)
4. [Segment naming](#4-segment-naming)
5. [The v1 Location artifact](#5-the-v1-location-artifact)
6. [Segment classifier](#6-segment-classifier)
7. [Reproducibility](#7-reproducibility)
8. [Limitations & next steps](#8-limitations--next-steps)

---

## 1. Data & cleaning

The raw file ([data dictionary](../data/raw/README.md)) has **2,537 rows × 16 columns**. Each row is one
transaction together with the account holder's attributes (age, occupation, balance).

`segmentation.data.clean` does three things, in the same order as the original notebook:

| Step | Effect |
|---|---|
| `dropna()` | Removes rows with any missing value (Dicoding injected roughly 20–30 per column) |
| `drop_duplicates()` | Removes exact duplicate rows (21 in the raw file) |
| Drop `TransactionID`, `AccountID`, `DeviceID`, `IP Address`, `MerchantID` | Identifiers carry no behavioural signal |

Result: **2,135 rows**. Rows were dropped rather than imputed because the rows with gaps make up a small
share of the data, and imputing behavioural values would put invented points into the clustering.

## 2. Feature selection

v2 clusters on four continuous behavioural features
(`BEHAVIOURAL_FEATURES` in [`config.py`](../src/segmentation/config.py)):

| Feature | Why it is included |
|---|---|
| `TransactionAmount` | Spending intensity |
| `AccountBalance` | Financial capacity |
| `CustomerAge` | Life stage |
| `TransactionDuration` | Digital engagement / friction |

**Excluded on purpose**

| Column | Reason |
|---|---|
| `LoginAttempts` | After IQR capping every value is 1, so the column is constant and carries no information |
| `Location` | 43 cities with about 50 rows each. Label-encoding it invents an order between cities (see §5); one-hot encoding adds 43 sparse dimensions that swamp the distance metric |
| `TransactionType`, `Channel`, `CustomerOccupation` | Kept out of the clustering and used to **profile** segments instead. That makes their alignment with the segments independent evidence of validity (Young Customers turn out 75% students without occupation being an input) |
| Dates | Absolute timestamps would need feature engineering (recency, frequency) that this snapshot doesn't support |

**Preprocessing** (`features.build_preprocessor`):

1. `IQRClipper` clips each feature to the Tukey fences `[Q1 − 1.5·IQR, Q3 + 1.5·IQR]`.
2. `StandardScaler` puts every feature on the same scale, so no feature dominates the Euclidean distance.

The clipper is a **fitted transformer** rather than a one-off pandas operation. The fences are learned on
the training data and stored inside the model, so a new customer at prediction time is clipped with the
same bounds. This avoids train/serve skew.

## 3. Choosing k

`clustering.scan_k` fits K-Means (`n_init=10`, `random_state=42`) for k = 2…10 and records inertia and
silhouette:

| k | 2 | 3 | 4 | **5** | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|
| Silhouette | 0.243 | 0.249 | 0.242 | **0.258** | 0.237 | 0.244 | 0.247 | 0.249 | 0.249 |

![k selection](../reports/figures/k_selection.png)

- **Silhouette is the selection criterion.** It peaks at k = 5.
- **The elbow is shown only for reference.** The inertia curve falls smoothly with no clear knee, so
  any "elbow" here would be a judgement call. (`clustering.elbow_k` implements the Kneedle method, which is
  what yellowbrick uses, and it is how the baseline reproduces v1's k = 4.)
- **What 0.258 means.** Silhouette runs from −1 to 1. Values around 0.25 mean points sit somewhat closer
  to their own centroid than to the next one: real structure, but with overlapping edges. That is normal
  for behavioural data. The segment centroids are clearly separated (see §4), but individual customers
  near the boundaries could reasonably belong to either side.

## 4. Segment naming

Segments are named automatically by `clustering.name_segments`. The rule: take each cluster centroid in
z-score space, find the feature with the largest absolute deviation, and map (feature, sign) to a name.
If that name is already taken, fall back to the next-largest trait.

![segment profiles](../reports/figures/segment_profiles.png)

| Segment | Defining trait (centroid z-score) | Profile |
|---|---|---|
| High-Value Spenders | TransactionAmount **+1.9σ** | avg $846 per transaction |
| Long-Session Users | TransactionDuration **+1.7σ** | avg 238 s sessions |
| Young Customers | CustomerAge **−1.0σ** (balance −0.9σ) | avg age 26, 75% students |
| Affluent Savers | AccountBalance **+1.4σ** | avg balance $10,462, 67% doctors |
| Senior Customers | CustomerAge **+1.0σ** | avg age 62, 65% retired |

The rule is deterministic, so the names are reproducible. However, if a retrain shuffles the
cluster ids, the names move with the traits rather than with the ids.

## 5. The v1 Location artifact

The original notebooks reported **k = 4, silhouette 0.441** and **1.0 accuracy for every classifier**. The
baseline mode (`--baseline`) reproduces those numbers exactly and shows where they come from.

**Cause.** v1 standardised the numeric columns but only label-encoded the categoricals, without scaling
them. `Location` became integers 0–42 with σ ≈ 12, while every other feature had σ = 1. In squared
Euclidean distance, `Location` therefore weighed roughly 150× more than any behavioural feature.

**Evidence 1: the clusters are location ranges.**

| v1 cluster | Location codes | Records | Avg amount | Avg balance | Avg age |
|---|---|---:|---:|---:|---:|
| 1 | 0–10 | 524 | $279 | $5,004 | 45 |
| 2 | 11–21 | 554 | $289 | $5,211 | 44 |
| 0 | 22–32 | 550 | $284 | $5,014 | 45 |
| 3 | 33–42 | 507 | $291 | $5,145 | 43 |

Behaviour is nearly identical across clusters. The "dominant" occupation and channel lead by only a few
percentage points (for example in cluster 0, Student is 28% versus 22–26% for the other three occupations).

**Evidence 2: the clusters are vertical bands in PCA space.** PC 1 is almost entirely the location code:

![v1 clusters in PCA space](../reports/figures/notebook_v1/clusters_pca.png)

**Evidence 3: one feature explains the classifier.** In notebook 02 the Decision Tree puts 100% of its
feature importance on `Location` and reaches 1.0 accuracy with depth 2 (4 leaves), which is three
thresholds on the location code.

**Why the silhouette was high.** Cutting one wide, evenly spread integer axis into four contiguous
intervals produces well-separated groups by construction. A high silhouette measures geometric
separation, not business meaning. That is why every v2 segment is also checked against variables that
were left out of the clustering (§2).

## 6. Segment classifier

**Goal.** Assign new customers to a segment with a lightweight, inspectable model, without re-running
K-Means.

**Design** (`classification.py`, `pipeline.run_v2`):

- **Input:** the four raw behavioural features. The target is the K-Means label.
- **Every candidate model is a full `Pipeline`:** `IQRClipper → StandardScaler → classifier`. The
  preprocessing is fitted on the training fold only.
- **Split:** stratified 70/30 train/test, `random_state=42`.
- **Candidates:** Decision Tree; Random Forest (100 trees); Logistic Regression (`max_iter=1000`); and a
  Random Forest tuned by `GridSearchCV` (81 configurations × 5 folds, weighted F1).
- **Model selection** uses **5-fold cross-validated weighted F1 on the training set only**. The test set
  is used once, to report the final numbers.

| Model | CV F1 (train) | Test accuracy | Test F1 |
|---|---:|---:|---:|
| Decision Tree | 0.934 | 0.956 | 0.956 |
| Random Forest | 0.960 | 0.963 | 0.963 |
| Random Forest (tuned: max_depth = 10, n_estimators = 100) | 0.961 | 0.953 | 0.953 |
| **Logistic Regression (selected)** | **0.987** | **0.984** | **0.984** |

**Why the linear model wins.** K-Means splits the scaled feature space into Voronoi cells, whose
boundaries are hyperplanes halfway between centroids. Multinomial logistic regression models exactly that
family of linear boundaries. Trees have to approximate oblique boundaries with many axis-aligned steps.
The tuned Random Forest scores slightly lower on test than the untuned one; that difference is within the
noise of a 641-row test set and is a reminder not to choose models by test score.

**Interpreting the scores.** Labels are cluster assignments, not ground truth. A test F1 of 0.984 means
the classifier reproduces the K-Means segmentation for 98.4% of unseen records. The remaining errors sit
near segment boundaries, where (per the silhouette) the assignment is ambiguous anyway.

## 7. Reproducibility

- All randomness is seeded (`RANDOM_STATE = 42` in `config.py`). K-Means uses `n_init=10`.
- `python -m segmentation.pipeline` regenerates every v2 artifact: `models/segmenter.joblib`,
  `models/segment_classifier.joblib`, `data/processed/segments.csv`, `reports/metrics.json`,
  `reports/segment_profiles.csv` and the figures in `reports/figures/`.
- `python -m segmentation.pipeline --baseline` regenerates the v1 numbers (k = 4, silhouette 0.441) and
  prints the location-code range for each cluster.
- The bundled models were trained with scikit-learn 1.9.1. Pickled models are not guaranteed to load
  across scikit-learn versions, so retrain after upgrading (it takes about a minute).
- The test suite (`pytest`) runs on synthetic data and checks determinism, the input contract and the
  end-to-end pipeline.

## 8. Limitations & next steps

**Limitations**

- **No stable customer key.** The 2,135 records come from 493 `AccountID`s, but 92% of accounts show
  more than one age and 89% more than one occupation (the dataset is partly synthetic). So the unit of
  analysis is a *customer-transaction record*, not a customer. On real data, aggregate to one row per
  customer first (mean/total spend, transaction frequency, recency, channel mix).
- **Single snapshot.** There are no temporal features (recency, frequency, trend). An RFM-style feature
  set would likely give stronger segments.
- **Location is unused.** It could be added in a principled way: grouped into regions, target-encoded
  against spend, or used purely for profiling.
- **Moderate separation.** A silhouette of 0.258 means boundary customers are ambiguous. Report segment
  membership as a probability (for example from `predict_proba`) where decisions depend on it.
- **K-Means assumptions.** It assumes roughly spherical clusters of similar size in the scaled space.

**Next steps**

1. Check stability: bootstrap the data, refit, and measure the adjusted Rand index between runs.
2. Compare Gaussian Mixture Models (soft assignments, elliptical clusters) and HDBSCAN (noise handling).
3. Build customer-level RFM features once a reliable customer key is available.
4. Add drift monitoring for the four input features and retrain on a schedule.
