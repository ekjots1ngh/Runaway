"""
Runway — payment-risk model
============================
Trains a model that predicts, for a newly-created invoice, the probability it
will be paid LATE and the expected number of days late — using ONLY information
known at invoice-creation time (no leakage from settlement dates).

Data: IBM "Finance Factoring — Late Payment Histories" (2,466 real invoices).
At the hackathon this same model scores your live Xero invoices via the MCP
server, and its output drives the cash-flow forecast and chase prioritisation.
"""

import json
import warnings
import numpy as np
import pandas as pd
from xgboost import XGBClassifier, XGBRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (roc_auc_score, average_precision_score,
                             precision_score, recall_score, f1_score,
                             confusion_matrix, mean_absolute_error)

warnings.filterwarnings("ignore")
RNG = 42

# ----------------------------------------------------------------------
# 1. Load + parse
# ----------------------------------------------------------------------
df = pd.read_csv("ar.csv")
for c in ["InvoiceDate", "DueDate", "SettledDate", "PaperlessDate"]:
    df[c] = pd.to_datetime(df[c], format="%m/%d/%Y", errors="coerce")

df = df.sort_values("InvoiceDate").reset_index(drop=True)

# Target: paid late?  (DaysLate > 0)  +  regression target: how many days late
df["is_late"] = (df["DaysLate"] > 0).astype(int)

# ----------------------------------------------------------------------
# 2. Leak-free features (known when the invoice is CREATED)
# ----------------------------------------------------------------------
df["credit_terms"]   = (df["DueDate"] - df["InvoiceDate"]).dt.days
df["invoice_month"]  = df["InvoiceDate"].dt.month
df["invoice_qtr"]    = df["InvoiceDate"].dt.quarter
df["invoice_dow"]    = df["InvoiceDate"].dt.dayofweek
df["disputed"]       = (df["Disputed"] == "Yes").astype(int)
df["paperless"]      = (df["PaperlessBill"] == "Electronic").astype(int)
df["log_amount"]     = np.log1p(df["InvoiceAmount"])

# Causal per-customer history: for each invoice, aggregate ONLY the customer's
# PRIOR invoices (strictly earlier). This mirrors what you'd know in production.
df["prior_count"]      = 0.0
df["prior_late_rate"]  = np.nan
df["prior_avg_late"]   = np.nan
df["prior_disp_rate"]  = np.nan
for cust, g in df.groupby("customerID"):
    idx = g.index
    late   = g["is_late"].values
    dlate  = g["DaysLate"].values
    disp   = g["disputed"].values
    for j in range(len(idx)):
        if j == 0:
            continue
        df.at[idx[j], "prior_count"]     = j
        df.at[idx[j], "prior_late_rate"] = late[:j].mean()
        df.at[idx[j], "prior_avg_late"]  = dlate[:j].mean()
        df.at[idx[j], "prior_disp_rate"] = disp[:j].mean()

# First-invoice customers have no history -> fill with global priors (cold start)
for col, val in [("prior_late_rate", df["is_late"].mean()),
                 ("prior_avg_late",  df["DaysLate"].mean()),
                 ("prior_disp_rate", df["disputed"].mean())]:
    df[col] = df[col].fillna(val)

# One-hot the country code (small cardinality)
df = pd.get_dummies(df, columns=["countryCode"], prefix="cc")

FEATURES = (["log_amount", "credit_terms", "disputed", "paperless",
             "invoice_month", "invoice_qtr", "invoice_dow",
             "prior_count", "prior_late_rate", "prior_avg_late", "prior_disp_rate"]
            + [c for c in df.columns if c.startswith("cc_")])

# ----------------------------------------------------------------------
# 3. Temporal split (train on the past, test on the future) — no shuffling
# ----------------------------------------------------------------------
cut = int(len(df) * 0.8)
train, test = df.iloc[:cut], df.iloc[cut:]
Xtr, Xte = train[FEATURES], test[FEATURES]
ytr, yte = train["is_late"], test["is_late"]

print(f"Train invoices: {len(train)}   Test invoices: {len(test)}")
print(f"Base late rate  train {ytr.mean():.3f}  |  test {yte.mean():.3f}\n")

# ----------------------------------------------------------------------
# 4a. Classifier — probability an invoice is paid late
# ----------------------------------------------------------------------
clf = XGBClassifier(n_estimators=350, max_depth=4, learning_rate=0.03,
                    subsample=0.9, colsample_bytree=0.8,
                    eval_metric="logloss", random_state=RNG)
clf.fit(Xtr, ytr)
proba = clf.predict_proba(Xte)[:, 1]
pred  = (proba >= 0.5).astype(int)

# Baseline: logistic regression on the same features
base = LogisticRegression(max_iter=1000).fit(Xtr, ytr)
base_proba = base.predict_proba(Xte)[:, 1]

auc      = roc_auc_score(yte, proba)
pr_auc   = average_precision_score(yte, proba)
base_auc = roc_auc_score(yte, base_proba)
tn, fp, fn, tp = confusion_matrix(yte, pred).ravel()

print("=" * 52)
print("LATE-PAYMENT CLASSIFIER  (predict P(paid late))")
print("=" * 52)
print(f"  ROC-AUC (XGBoost)     : {auc:.3f}")
print(f"  ROC-AUC (logistic)    : {base_auc:.3f}   <- baseline")
print(f"  PR-AUC                : {pr_auc:.3f}")
print(f"  Precision @0.5        : {precision_score(yte, pred):.3f}")
print(f"  Recall    @0.5        : {recall_score(yte, pred):.3f}")
print(f"  F1        @0.5        : {f1_score(yte, pred):.3f}")
print(f"  Confusion [tn fp / fn tp]: [{tn} {fp} / {fn} {tp}]\n")

# ----------------------------------------------------------------------
# 4b. Regressor — expected days late (for the cash-flow timing)
# ----------------------------------------------------------------------
reg = XGBRegressor(n_estimators=400, max_depth=4, learning_rate=0.03,
                   subsample=0.9, colsample_bytree=0.8, random_state=RNG)
reg.fit(Xtr, train["DaysLate"])
dl_pred = np.clip(reg.predict(Xte), 0, None)
mae      = mean_absolute_error(test["DaysLate"], dl_pred)
mae_base = mean_absolute_error(test["DaysLate"],
                               np.full(len(test), train["DaysLate"].mean()))
print("=" * 52)
print("DAYS-LATE REGRESSOR  (predict how many days late)")
print("=" * 52)
print(f"  MAE (XGBoost)         : {mae:.2f} days")
print(f"  MAE (predict-the-mean): {mae_base:.2f} days   <- baseline")
print(f"  Improvement           : {(1-mae/mae_base)*100:.0f}% lower error\n")

# ----------------------------------------------------------------------
# 5. What drives the risk (feature importance)
# ----------------------------------------------------------------------
imp = (pd.Series(clf.feature_importances_, index=FEATURES)
       .sort_values(ascending=False).head(8))
print("=" * 52)
print("TOP DRIVERS OF LATE PAYMENT")
print("=" * 52)
for f, v in imp.items():
    print(f"  {f:<18} {v:.3f}")

# ----------------------------------------------------------------------
# 6. Score the live Xero invoices (the 5 sample clients in the app).
#    In production these feature dicts come straight from the Xero MCP server.
# ----------------------------------------------------------------------
def score(inv):
    row = {f: 0 for f in FEATURES}
    row["log_amount"]      = np.log1p(inv["amount"])
    row["credit_terms"]    = inv["terms"]
    row["disputed"]        = inv["disputed"]
    row["paperless"]       = inv["paperless"]
    row["invoice_month"]   = inv["month"]
    row["invoice_qtr"]     = (inv["month"] - 1) // 3 + 1
    row["invoice_dow"]     = inv["dow"]
    row["prior_count"]     = inv["prior_count"]
    row["prior_late_rate"] = inv["prior_late_rate"]
    row["prior_avg_late"]  = inv["prior_avg_late"]
    row["prior_disp_rate"] = inv["prior_disp_rate"]
    if f"cc_{inv['cc']}" in row:
        row[f"cc_{inv['cc']}"] = 1
    X = pd.DataFrame([row])[FEATURES]
    p = float(clf.predict_proba(X)[0, 1])
    d = float(np.clip(reg.predict(X)[0], 0, None))
    return p, d

# 5 sample Xero clients (mirrors runway.html). prior_* = their track record.
sample = {
  "Selfridges Concessions":  dict(amount=8400, terms=30, disputed=0, paperless=1, month=7, dow=2, prior_count=9,  prior_late_rate=0.22, prior_avg_late=1.5, prior_disp_rate=0.05, cc=391),
  "Boutique Verre":          dict(amount=2100, terms=30, disputed=1, paperless=0, month=6, dow=4, prior_count=5,  prior_late_rate=0.55, prior_avg_late=7.0, prior_disp_rate=0.40, cc=406),
  "Aanya Weddings Ltd":      dict(amount=3650, terms=30, disputed=0, paperless=0, month=6, dow=1, prior_count=6,  prior_late_rate=0.45, prior_avg_late=5.0, prior_disp_rate=0.20, cc=391),
  "The Craft Market":        dict(amount=940,  terms=45, disputed=0, paperless=1, month=7, dow=3, prior_count=12, prior_late_rate=0.08, prior_avg_late=0.4, prior_disp_rate=0.02, cc=818),
  "R. Kaur (custom order)":  dict(amount=1280, terms=30, disputed=1, paperless=0, month=5, dow=5, prior_count=2,  prior_late_rate=0.60, prior_avg_late=9.0, prior_disp_rate=0.50, cc=770),
}
print("\n" + "=" * 52)
print("LIVE SCORING — your Xero invoices")
print("=" * 52)
scored = {}
for name, inv in sample.items():
    p, d = score(inv)
    scored[name] = {"p_late": round(p, 3), "exp_days_late": round(d, 1),
                    "reliability": round(1 - p, 3)}
    print(f"  {name:<24} P(late)={p:5.1%}   exp. {d:4.1f}d late")

# Export for the app
out = {"metrics": {"auc": round(auc, 3), "base_auc": round(base_auc, 3),
                   "pr_auc": round(pr_auc, 3), "mae": round(mae, 2),
                   "mae_base": round(mae_base, 2), "n_train": len(train),
                   "n_test": len(test), "n_total": len(df)},
       "top_drivers": {k: round(v, 3) for k, v in imp.items()},
       "scored_clients": scored}
with open("model_output.json", "w") as f:
    json.dump(out, f, indent=2)
print("\nSaved model_output.json")

# Persist the trained model so the live agent can score real Xero invoices.
# NOTE: This model is trained ONLY on the public IBM dataset. Xero's Developer
# Terms (2 Mar 2026) forbid training on Xero API data — we never do. We only
# *score* live Xero invoices with this pre-trained model, which is compliant.
import joblib
joblib.dump({"clf": clf, "reg": reg, "features": FEATURES}, "payment_model.joblib")
print("Saved payment_model.joblib  (load with scorer.py to score live invoices)")
