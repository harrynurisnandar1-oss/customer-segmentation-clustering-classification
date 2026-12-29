# Model Card: Customer Segment Classifier (v2)

Assigns a bank customer-transaction record to one of five behavioural segments discovered by K-Means.
Format follows the "Model Cards for Model Reporting" structure (Mitchell et al., 2019).

## Model details

| | |
|---|---|
| **Artifact** | [`models/segment_classifier.joblib`](../models/segment_classifier.joblib) |
| **Model** | Multinomial Logistic Regression (`max_iter=1000`) |
| **Full pipeline** | `IQRClipper` (Tukey fences learned at fit time) → `StandardScaler` → `LogisticRegression` |
| **Version** | 2.0.0 (`pipeline: v2`) |
| **Selection** | Best 5-fold CV weighted F1 among Decision Tree, Random Forest, tuned Random Forest and Logistic Regression |
| **Training code** | [`src/segmentation/pipeline.py`](../src/segmentation/pipeline.py) (`run_v2`) |
| **Framework** | scikit-learn 1.9.1, Python 3.14 |
| **License** | MIT |
| **Author** | Harry Nur Isnandar |

The artifact is a Python dict (a "bundle"):

```python
{
    "model": Pipeline(...),            # call .predict(X) / .predict_proba(X)
    "model_name": "Logistic Regression",
    "features": ["TransactionAmount", "AccountBalance", "CustomerAge", "TransactionDuration"],
    "segment_names": {0: "High-Value Spenders", 1: "Long-Session Users", 2: "Young Customers",
                      3: "Affluent Savers", 4: "Senior Customers"},
    "version": "v2",
}
```

A companion artifact, [`models/segmenter.joblib`](../models/segmenter.joblib), holds the fitted
preprocessing + K-Means pipeline that defines the segments.

## Intended use

**Intended:**
- Assigning new or unlabelled customer records to an existing segment for **marketing analysis,
  campaign targeting, product design and reporting**.
- Portfolio and teaching demonstration of a clustering-then-classification workflow.

**Out of scope (do not use for):**
- Credit, lending, pricing, insurance or eligibility decisions.
- Fraud detection. The source dataset was built for fraud research, but this model has never seen fraud
  labels and says nothing about fraud risk.
- Any automated decision with legal or similarly significant effects on a person.

## Input contract

| Column | Type | Unit | Observed in training data | Clipped to (learned fences) |
|---|---|---|---|---|
| `TransactionAmount` | float | currency | $0.26 – $1,831 (mean $298) | upper fence ≈ $927: larger amounts are treated as $927 |
| `AccountBalance` | float | currency | $102 – $14,978 | ≈ $17,104 (no training value reaches it) |
| `CustomerAge` | int/float | years | 18 – 80 | 107 (no training value reaches it) |
| `TransactionDuration` | int/float | seconds | 10 – 300 | 313 (no training value reaches it) |

- All four columns are required. Extra columns are ignored by the model and passed through to the output.
- Missing values are **rejected** with an error (no silent imputation).
- Values beyond the learned fences are clipped before scaling, so very large transactions all look like
  ≈ $927 to the model. Inputs far outside the observed ranges (for example age 120) are extrapolation and
  should not be trusted.

```bash
python -m segmentation.predict --input customers.csv --output scored.csv
```

## Training data

- 2,135 records left after cleaning 2,537 raw rows (drop missing values, exact duplicates and identifier
  columns). Source: a Dicoding-modified version of the Kaggle *Bank Transaction Dataset for Fraud
  Detection*. See the [data dictionary](../data/raw/README.md).
- Labels: K-Means (k = 5, chosen by silhouette 0.258) cluster assignments on the four scaled features.
- Split: stratified 70/30 → 1,494 train / 641 test, `random_state=42`.

## Metrics

Weighted averages over the five segments:

| Model | CV F1 (train, 5-fold) | Test accuracy | Test F1 |
|---|---:|---:|---:|
| **Logistic Regression (deployed)** | **0.987** | **0.984** | **0.984** |
| Random Forest | 0.960 | 0.963 | 0.963 |
| Random Forest (tuned) | 0.961 | 0.953 | 0.953 |
| Decision Tree | 0.934 | 0.956 | 0.956 |

Segment sizes in the training data: High-Value Spenders 314, Long-Session Users 306, Young Customers 532,
Affluent Savers 432, Senior Customers 551.

### Evaluation caveat

The labels are produced by K-Means, not observed outcomes. These metrics measure **how faithfully the
classifier reproduces the segmentation**, not whether the segments predict any business outcome. The
segmentation itself is only moderately separated (silhouette 0.258), so records near segment boundaries
are ambiguous by nature. Use `bundle["model"].predict_proba(X)` to see how confident an assignment is.

## Limitations

- **Unit of analysis.** Records are transactions with the account holder's attributes at the time, not
  deduplicated customers (493 account IDs with inconsistent demographics). Segment a customer on an
  aggregated profile where possible.
- **Snapshot, not behaviour over time.** There are no recency or frequency features. Segments may shift
  as spending patterns change.
- **Dataset.** Partly synthetic and modified for teaching. Segment definitions may not carry over to real
  bank data without retraining.
- **Version sensitivity.** Pickled scikit-learn models may not load in other scikit-learn versions.
  Retrain with `python -m segmentation.pipeline`.

## Ethical considerations

- **Age is an input feature**, and two segments (Young Customers, Senior Customers) are largely defined
  by it. Occupation is not an input but lines up strongly with segments (students, doctors, retirees).
  Segment-based treatment can therefore act as a proxy for age. In many jurisdictions that is a protected
  characteristic for credit and employment. Restrict use to the intended purposes above.
- Segment names are descriptive shorthand generated from centroid statistics. Do not present them to
  customers or treat them as judgements about individuals.
- The training data contains no direct identifiers after cleaning. The raw file includes device, IP and
  account identifiers, which the pipeline drops before modelling.

## Maintenance

- **Retrain** when new data arrives, when the input distributions drift, or when scikit-learn is
  upgraded: `python -m segmentation.pipeline` (about 1 minute; add `--skip-tuning` for a fast run).
- After retraining, check `reports/metrics.json` (silhouette, chosen k, CV and test F1) and
  `reports/segment_profiles.csv`, and confirm the segment names still describe the profiles.
- Details of the method: [METHODOLOGY.md](METHODOLOGY.md).
