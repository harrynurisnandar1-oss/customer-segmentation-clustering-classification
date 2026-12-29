# Raw data

`bank_transactions.csv`: 2,537 rows × 16 columns. Each row is one bank transaction together with the
account holder's attributes at that time.

| Column | Description | Role in the v2 pipeline |
|---|---|---|
| TransactionID, AccountID, DeviceID, IP Address, MerchantID | Identifiers | Dropped before modelling |
| TransactionAmount | Transaction value | **Clustering + classifier input** |
| AccountBalance | Balance after the transaction | **Clustering + classifier input** |
| CustomerAge | Age in years (18–80) | **Clustering + classifier input** |
| TransactionDuration | Session length in seconds | **Clustering + classifier input** |
| CustomerOccupation | Doctor / Engineer / Retired / Student | Segment profiling only |
| Channel | ATM / Branch / Online | Segment profiling only |
| TransactionType | Debit / Credit | Segment profiling only |
| Location | US city of the transaction (43 values) | Not used (see [Methodology §2](../../docs/METHODOLOGY.md#2-feature-selection)) |
| LoginAttempts | Login attempts before the transaction | Not used (constant after outlier capping) |
| TransactionDate, PreviousTransactionDate | Timestamps | Not used |

**Data quality.** Every column has roughly 20–30 missing values, and there are 21 exact duplicate rows.
Cleaning leaves 2,135 rows. `AccountID` is not a reliable customer key: the 2,135 rows map to 493
accounts, but most accounts show several different ages and occupations. Treat each row as a
customer-transaction record.

**Source.** A version of the Kaggle
[Bank Transaction Dataset for Fraud Detection](https://www.kaggle.com/datasets/valakhorasani/bank-transaction-dataset-for-fraud-detection)
modified by Dicoding for its *Belajar Machine Learning untuk Pemula* course (missing values and
duplicates were injected). Results will differ if you use the original Kaggle file.

The pipeline reads this file. If it is missing, the pipeline downloads the public export at the URL in
[`src/segmentation/config.py`](../../src/segmentation/config.py).
