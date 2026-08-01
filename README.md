# 🚢 Titanic Survival Prediction — Bagged Random Forest Ensemble

**A classic benchmark, treated like a real audit: two ensemble strategies compared head-to-head, feature importance validated with Leave-One-Feature-Out testing, and every result checked against its own numbers rather than taken at face value.**

![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Bagging%20%2B%20RandomForest-orange?logo=scikitlearn)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

---

## 📌 Overview

Titanic survival prediction is the best-known proving ground in applied ML — not because the problem is hard, but because it's a clean test of *methodology*: how you handle missing data, encode categoricals responsibly, compare ensembling strategies, and — most importantly — how honestly you audit your own results before shipping them.

This project trains two different Random-Forest-based ensembles on the same data, compares them directly, and then goes one step further: it re-checks the notebook's own printed numbers against each other, catches an internal inconsistency in a downstream analysis step, and documents exactly why it happened. That audit is the real deliverable here, alongside the models themselves.

---

## 📊 Dataset

| Attribute | Detail |
|---|---|
| Source | Classic Kaggle-style Titanic dataset (train/test split, hosted CSV endpoints) |
| Training Rows | 891 passengers, 11 columns |
| Held-out Test Rows | 418 passengers (unlabeled — for submission) |
| Target | `Survived` (0/1) |
| Missing Data | `Age` — 177 missing (median-imputed) · `Cabin` — 687 missing, ~77% (filled `"Unknown"`) · `Embarked` — 2 missing (mode-imputed) |

---

## ⚙️ Pipeline

```mermaid
flowchart LR
    A[Train/Test CSV<br/>891 + 418 rows] --> B[Missing Value Imputation<br/>median / mode / Unknown]
    B --> C[One-Hot Encoding<br/>Name, Sex, Ticket, Cabin, Embarked]
    C --> D[Train/Test Split<br/>80 / 20]
    D --> E[StandardScaler<br/>fit on train only]
    E --> F[BaggingClassifier<br/>100 × RandomForestClassifier]
    F --> G[Evaluation<br/>Accuracy · Confusion Matrix · Classification Report]
    G --> H[Feature Importance<br/>+ LOFO Validation]
    H --> I[6-Feature Reduced<br/>Random Forest]
    I --> J[Kaggle Test Set<br/>Submission File]
```

---

## 🧠 Models Compared

| Model | Features | Configuration |
|---|---|---|
| **Bagged Random Forest** | 1,725 (post One-Hot Encoding) | `BaggingClassifier(estimator=RandomForestClassifier(), n_estimators=100)` on standardized features |
| **Reduced Random Forest** | 6 (importance-filtered) | `RandomForestClassifier(n_estimators=100, criterion='entropy')` on `Sex_male, Fare, Age, Pclass, Cabin_Unknown, SibSp` |

---

## 📈 Results

| Model | Train Accuracy | Test Accuracy |
|---|---|---|
| Bagged Random Forest (1,725 features) | 94.94% | **82.68%** |
| Reduced Random Forest (6 features) | 98.17% | 80.45% |

**Classification report — Bagged Random Forest (test set, n=179):**

| Class | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| Not Survived | 0.80 | 0.93 | 0.86 | 105 |
| Survived | 0.88 | 0.68 | 0.76 | 74 |
| **Accuracy** | | | **0.83** | 179 |

---

## 🖼️ Visuals

**Confusion Matrix — Bagged Random Forest**
![Confusion Matrix](assets/confusion_matrix.png)

**Top Feature Importances** *(from the last successfully computed Random Forest run — see Finding #3 below for why this matters)*
![Feature Importance](assets/feature_importance.png)

---

## 🔎 Key Findings — An Honest Audit

The headline number is 82.68% accuracy. The more valuable part of this project is what turned up while checking that number against everything else the notebook printed.

**1. Bagging a Random Forest builds up to ~10,000 trees to solve a 12-feature problem — and barely earns it.** `RandomForestClassifier` already bootstrap-aggregates internally (100 trees by default). Wrapping it in `BaggingClassifier(n_estimators=100)` trains 100 *independent full forests* — as many as 10,000 total trees. The payoff is thin: a single, untuned Random Forest on just 6 hand-picked features reaches 80.45% test accuracy — within 2 points of the massive ensemble, at a fraction of the compute cost.

**2. One-Hot Encoding `Name` and `Ticket` blew the feature space up from 10 columns to 1,725 — and most of it is structurally useless at prediction time.** Passenger names and ticket numbers are effectively unique per person, so encoding them creates thousands of near-single-use columns. Since names and tickets essentially never repeat between the 891-row training set and the 418-row test set, the vast majority of those columns are guaranteed to be zero for every test-set prediction after the `reindex(..., fill_value=0)` step — capacity spent during training that contributes nothing at inference. `Sex`, `Pclass`, `Cabin_Unknown`, and `Embarked` are the categorical fields actually worth encoding here.

**3. The feature-importance table is out of sync with the final model.** `rf.feature_importances_` correctly throws an `AttributeError` in the saved notebook — `rf` is a `BaggingClassifier`, and only its individual estimators expose that attribute. But the importance table shown immediately after is populated with real numbers, meaning it was computed during an earlier run when `rf` was still a plain `RandomForestClassifier`, and it never got recalculated once the model changed. The notebook's own saved execution counter had climbed past 170 re-runs — a clear fingerprint of out-of-order cell execution, which shows up across this portfolio's other notebooks too. **Fix: Restart & Run All before the final commit**, so every printed number reflects the model actually being scored.

**4. The reported "LOFO best accuracy" doesn't reconcile with its own printed numbers.** All six Leave-One-Feature-Out performance-drop values are positive — meaning, by the loop's own logic, removing any single feature made results worse, and the running best should never have moved past the 82.68% starting point. Yet the notebook reports an "LOFO Derived Best Accuracy" of 84.36%. That's the same stale-state issue as Finding #3, not a real result. The *feature ranking* is still trustworthy, though: `Sex` dominates by a wide margin (an 11-point accuracy hit if removed) — consistent with the historical "women and children first" evacuation pattern.

**5. Test-set imputation used the test set's own statistics instead of the training set's.** `Age` and `Embarked` in the held-out file are filled using the test set's own median/mode rather than values learned from training data — a small but real inconsistency, especially next to the `StandardScaler` step in the same notebook, which correctly fits only on train and transforms test.

---

## 🛠️ Tech Stack

| Category | Tools |
|---|---|
| Language | Python 3 |
| Data Handling | pandas, NumPy |
| Modeling | scikit-learn (`BaggingClassifier`, `RandomForestClassifier`) |
| Evaluation | scikit-learn metrics (accuracy, confusion matrix, classification report) |
| Visualization | Matplotlib, Seaborn |

---

## 🚀 How to Run

```bash
git clone https://github.com/vishnusai2005/Titanic-Survival-Prediction.git
cd Titanic-Survival-Prediction
pip install -r requirements.txt
jupyter notebook Titanic_bagging.ipynb
```

No local data download needed — the notebook pulls both the train and test CSVs directly from their hosted URLs.

**requirements.txt**
```
pandas
numpy
matplotlib
seaborn
scikit-learn
jupyter
```

---

## 📁 Repository Structure

```
├── Titanic_bagging.ipynb   # Full notebook: cleaning → encoding → two ensemble models → audit
├── assets/                 # Charts referenced in this README
├── README.md
└── requirements.txt
```

---

## 🗺️ Roadmap

- [ ] Restart & Run All end-to-end before any future commit, to eliminate the stale-state issues in Findings #3 and #4
- [ ] Replace `pd.get_dummies` + manual `.fillna()` with the already-imported `Pipeline` / `ColumnTransformer` / `SimpleImputer` / `OneHotEncoder` for a single leak-safe preprocessing pipeline
- [ ] Drop or hash-bucket `Name` and `Ticket` instead of one-hot encoding them raw
- [ ] Replace the Bagging-of-Random-Forest with a single, properly tuned `RandomForestClassifier` (GridSearchCV over `max_depth`, `min_samples_leaf`, `max_features`) and compare compute cost vs. accuracy directly
- [ ] Stratified K-Fold cross-validation for a more reliable accuracy estimate than a single 80/20 split
- [ ] Re-run LOFO with the correct baseline (the reduced model's own test accuracy, not the full ensemble's)

---

## 👤 About the Author

**Vydhyam Vishnusai** — Final-year B.Tech CSE (AI & ML) student building a portfolio of end-to-end ML projects, from data diagnostics to deployment-ready pipelines.

- 🔗 LinkedIn: [in/vishnusai-vydhyam](https://linkedin.com/in/vishnusai-vydhyam)
- 🐦 X (Twitter): [@VishnusaiSaii](https://x.com/VishnusaiSaii)

---

