# 🏦 Interest Rate Prediction

**Regression model predicting the interest rate a customer would be offered, using pre-pricing customer and loan attributes.**

> Part of a 5-model series on the same dataset (`loan_data.csv`), each answering a different business question. This repo covers **interest rate prediction** only. A combined README comparing all 5 models will be published separately once every model is completed.

**Dataset:** [Bank Loan Data — Kaggle](https://www.kaggle.com/datasets/udaymalviya/bank-loan-data) — 45,000 records, 14 columns

| Item | Detail |
|------|--------|
| **Target** | `loan_int_rate` (%) |
| **Problem type** | Regression |
| **Models** | Linear Regression (baseline) → Random Forest → Hyperparameter Tuning |
| **Stack** | Python, Pandas, Scikit-learn, Matplotlib, Seaborn, Tableau |

---

## 🎯 Goal & Why This Model Was Built

Banks price loans using **risk-based pricing**: riskier borrowers get charged a higher interest rate to compensate for the higher chance of default, rather than being rejected outright. The business question here:

> *"Given what we know about a customer and the loan they're requesting — before we've decided anything — can we predict what interest rate they'd realistically be offered?"*

This matters for two practical reasons: (1) a pricing model lets a bank **quote a rate instantly** at the point of application instead of routing every applicant through manual underwriting, and (2) it's the natural pairing to Model 2 (default prediction) — a customer's predicted default risk is exactly the kind of signal that should feed into their interest rate.

Unlike Model 1, `loan_amnt` (the requested loan size) is **kept** as a predictor here, because the size of the loan being requested is genuinely known and relevant before a rate is set — a $500 loan and a $30,000 loan are priced differently even for an identical borrower profile.

---

## 📁 Repository Structure

```
interest-rate-prediction/
│
├── model4_interest_rate_prediction.ipynb          # Main notebook — clean (no outputs)
├── model4_interest_rate_prediction_results.ipynb  # Notebook with all outputs & charts
├── model4_interest_rate_prediction.py             # Standalone Python script
├── loan_data.csv                                   # Dataset (45,000 rows)
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 🔁 ML Pipeline

```
Raw Data (CSV)
    │
    ▼
1. Data Loading & Inspection
   └── Target stats: mean 11.01%, std 2.98%, range 5.42%–20.00%
    │
    ▼
2. Preprocessing
   ├── Drop leakage (loan_percent_income, loan_status)
   ├── loan_amnt is KEPT as a predictor (unlike Model 1)
   ├── Impute missing values (median) — no missing values found
   └── One-hot encode 5 categorical columns (done ONCE only)
    │
    ▼
3. Feature Engineering
   ├── Income_per_Emp_Year = person_income / (person_emp_exp + 1)
   ├── Credit_History_per_Age = cb_person_cred_hist_length / (person_age + 1)
   └── Loan_to_Income_Ratio = loan_amnt / (person_income + 1)  [rebuilt, not the leaked column]
    │
    ▼
4. Train-Test Split (80/20, random_state=42)
   ├── Training set: 36,000 rows
   └── Test set    :  9,000 rows
    │
    ▼
5. StandardScaler — fit on TRAIN only, transform TEST separately
    │
    ▼
6. Model Training & Evaluation
   ├── Linear Regression (baseline)
   └── Random Forest Regressor (default)
    │
    ▼
7. Hyperparameter Tuning (RandomizedSearchCV, 3-fold CV)
    │
    ▼
8. Feature Importance (from tuned model only)
    │
    ▼
9. Tableau Export (test-set rows only — 9,000 rows)
```

---

## 📊 Results

### Target Variable — `loan_int_rate`

| Stat | Value |
|------|-------|
| Mean | 11.01% |
| Std | 2.98% |
| Min | 5.42% |
| 25% | 8.59% |
| Median | 11.01% |
| 75% | 12.99% |
| Max | 20.00% |

### Test Set Performance (9,000 rows)

| Model | MAE | RMSE | R² |
|-------|-----|------|----|
| Linear Regression (baseline) | 2.2962 | 2.8327 | 0.0679 |
| Random Forest (default) | 2.2678 | 2.8077 | 0.0843 |
| **Random Forest (tuned)** | **2.2639** | **2.7925** | **0.0942** |

### Cross-Validation R² (5-fold, training set only)

| Model | Mean R² | Std |
|-------|---------|-----|
| Linear Regression | 0.0707 | ±0.0037 |
| Random Forest | 0.0895 | ±0.0074 |

### Best Hyperparameters (RandomizedSearchCV)

```python
{
    'n_estimators':      200,
    'max_depth':         30,
    'min_samples_split': 2,
    'min_samples_leaf':  4,
    'max_features':      'sqrt'
}
```

---

## 🔍 Feature Importance (Tuned Random Forest)

| Rank | Feature | Importance | Note |
|------|---------|-----------|------|
| 1 | `Loan_to_Income_Ratio` | 0.1318 | ✨ Engineered feature |
| 2 | `loan_amnt` | 0.1280 | |
| 3 | `person_income` | 0.1244 | |
| 4 | `Income_per_Emp_Year` | 0.1074 | ✨ Engineered feature |
| 5 | `credit_score` | 0.1036 | |
| 6 | `Credit_History_per_Age` | 0.0749 | ✨ Engineered feature |
| 7 | `previous_loan_defaults_on_file` | 0.0537 | |
| 8 | `person_age` | 0.0536 | |

All 3 engineered features land in the top 6 — the ratio-based signals (loan size relative to income, income relative to tenure, credit history relative to age) matter more than any single raw attribute, which lines up with how risk-based pricing works in practice.

---

## 💼 Real-World Application — and an Honest Read of the Result

### What the numbers actually say

An R² of **0.094** means this model explains only about **9.4% of the variation** in interest rates — the remaining ~90% is driven by factors not captured here. The MAE of **2.26 percentage points** is only modestly better than simply guessing the average rate for every customer (which would give an MAE close to the target's natural spread, ~2.4 points for this distribution). In plain terms: **this model is directionally useful but far from precise enough to set a real customer's rate on its own.**

### Why the signal is weak — and why that's expected here

The features that came out on top (`Loan_to_Income_Ratio`, `loan_amnt`, `person_income`, `credit_score`) are exactly the ones a risk-based pricing model *should* lean on — so the model has learned something directionally sensible. The low R² likely comes from what's **missing** from this dataset rather than a flawed approach:
- **The macro rate environment at time of application** — the same borrower profile gets priced differently in a low-rate year versus a high-rate year, and this dataset has no timestamp to capture that.
- **Loan term/duration** — a longer repayment term typically carries a different rate than a shorter one for an identical borrower, and this attribute isn't present here.
- **Lender-specific pricing policy and negotiation** — real-world rates often follow discrete risk tiers ("Tier A: 7–9%, Tier B: 10–12%...") set by policy, plus some manual underwriter discretion, rather than a smooth function of the applicant's numeric attributes.

### How this model could still be used in practice

1. **A starting-point estimate, not a final quote.** Feed the predicted rate into a loan officer's workflow as a suggested midpoint, with the officer adjusting for factors the model doesn't see (loan term, current market rates, promotional offers).
2. **Combined with Model 2's default probability.** Rather than relying on this regression alone, a more robust real-world pricing system would use Model 2's predicted default risk to assign a risk tier, then apply a rate band per tier — closer to how banks actually price loans, and likely to perform better than a single continuous regression.
3. **A monitoring tool, not a pricing engine.** Because the top features are all sensible risk signals, this model is useful for **flagging pricing inconsistencies** — e.g., two similar-risk applicants who received very different rates — rather than setting the rate itself.

### What would improve this model

Adding `loan_term_months` (if available), an interest-rate-environment indicator (e.g., prevailing benchmark rate at time of application), and treating pricing as **tiered/bucketed** rather than purely continuous would likely close a meaningful part of the gap between this model's ~9% explained variance and how banks actually set rates in practice.

---

## 🛡️ Data Leakage Prevention

| Column | Why Excluded |
|--------|-------------|
| `loan_percent_income` | = `loan_amnt / person_income` — a pre-baked ratio; rebuilt from scratch as `Loan_to_Income_Ratio` instead, using only legitimate pre-pricing inputs |
| `loan_status` | Approval/default outcome is determined **after** pricing, not before |

`loan_amnt` is **intentionally kept** — unlike Model 1, the requested loan size is a legitimate, known input to a pricing decision.

Additional safeguards:
- `StandardScaler` fitted **only on `X_train`**
- `get_dummies` called **once only** in preprocessing
- Tableau export uses **`X_test.index`** — no training rows

---

## 📈 Tableau Export Files

| File | Content |
|------|---------|
| `interest_rate_tableau_export.csv` | Test-set rows (9,000) with `loan_int_rate` (actual), `Predicted_Int_Rate`, `Prediction_Error`, `Abs_Error` |
| `feature_importance_intrate.csv` | `Feature`, `Importance_Score` from the tuned model |
| `model4_metrics_summary.csv` | `Model`, `MAE`, `RMSE`, `R²` for all 3 models |

Dashboard link: *(add your published Tableau Public URL here once the dashboard is live)*

---

## 🛠️ Setup & Usage

### Option A — Jupyter Notebook
```bash
git clone https://github.com/angelaadida/interest-rate-prediction.git
cd interest-rate-prediction
pip install -r requirements.txt
jupyter notebook model4_interest_rate_prediction.ipynb
```

### Option B — Python Script
```bash
python model4_interest_rate_prediction.py
```

> Make sure `loan_data.csv` is in the same folder.

---

## 🧠 Key Technical Decisions

| Decision | Why |
|----------|-----|
| Keep `loan_amnt` as a predictor | The requested loan size is a legitimate, known input to a real pricing decision — unlike Model 1, this isn't leakage |
| Rebuild `Loan_to_Income_Ratio` instead of using `loan_percent_income` | Same underlying signal, but derived only from features available before pricing, not the original (excluded) column |
| Report a modest R² transparently | An honest 9.4% is more useful than an inflated number — it correctly signals that key pricing drivers (loan term, rate environment, policy tiers) are missing from this dataset |
| Scale after split | Fitting scaler on full data leaks test statistics |
| Export test rows only | In-sample predictions inflate apparent accuracy |

---

## 📚 References

- [Dataset: Kaggle — udaymalviya/bank-loan-data](https://www.kaggle.com/datasets/udaymalviya/bank-loan-data)
- [Scikit-learn: RandomForestRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestRegressor.html)
- [Scikit-learn: RandomizedSearchCV](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.RandomizedSearchCV.html)
- [Tableau Public](https://public.tableau.com/)
