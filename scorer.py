"""
scorer.py — score live Xero invoices with the pre-trained payment-risk model.

Compliance note: the model in payment_model.joblib was trained ONLY on the
public IBM accounts-receivable dataset. Per Xero's Developer Terms (2 Mar 2026)
we never train on Xero API data — we only run inference on it here.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
import joblib

_BUNDLE = None


def _load():
    global _BUNDLE
    if _BUNDLE is None:
        _BUNDLE = joblib.load("payment_model.joblib")
    return _BUNDLE


def score_features(feat: dict) -> dict:
    """feat keys: amount, terms, disputed(0/1), paperless(0/1), month, dow,
    prior_count, prior_late_rate, prior_avg_late, prior_disp_rate, cc."""
    b = _load()
    features = b["features"]
    row = {f: 0 for f in features}
    row["log_amount"]      = float(np.log1p(feat.get("amount", 0)))
    row["credit_terms"]    = feat.get("terms", 30)
    row["disputed"]        = feat.get("disputed", 0)
    row["paperless"]       = feat.get("paperless", 1)
    row["invoice_month"]   = feat.get("month", 1)
    row["invoice_qtr"]     = (feat.get("month", 1) - 1) // 3 + 1
    row["invoice_dow"]     = feat.get("dow", 0)
    row["prior_count"]     = feat.get("prior_count", 0)
    row["prior_late_rate"] = feat.get("prior_late_rate", 0.36)
    row["prior_avg_late"]  = feat.get("prior_avg_late", 3.4)
    row["prior_disp_rate"] = feat.get("prior_disp_rate", 0.23)
    cc = f"cc_{feat.get('cc', '')}"
    if cc in row:
        row[cc] = 1
    X = pd.DataFrame([row])[features]
    p = float(b["clf"].predict_proba(X)[0, 1])
    d = float(np.clip(b["reg"].predict(X)[0], 0, None))
    return {"p_late": round(p, 3), "exp_days_late": round(d, 1),
            "reliability": round(1 - p, 3)}


def features_from_xero(invoice: dict, contact_history: dict) -> dict:
    """Map a Xero invoice + the contact's prior payment history into model input.

    invoice: {'Total': float, 'Date': 'YYYY-MM-DD', 'DueDate': 'YYYY-MM-DD',
              'HasErrors'/'disputed': bool, 'SentToContact'/'paperless': bool,
              'Contact': {'Name': str}}
    contact_history: {'prior_count': int, 'prior_late_rate': float,
                      'prior_avg_late': float, 'prior_disp_rate': float}
    """
    d0 = pd.to_datetime(invoice.get("Date"))
    d1 = pd.to_datetime(invoice.get("DueDate"))
    terms = int((d1 - d0).days) if (d0 is not None and d1 is not None) else 30
    return {
        "amount": float(invoice.get("Total", 0)),
        "terms": terms,
        "disputed": int(bool(invoice.get("disputed", invoice.get("HasErrors", False)))),
        "paperless": int(bool(invoice.get("paperless", invoice.get("SentToContact", True)))),
        "month": int(d0.month) if d0 is not None else 1,
        "dow": int(d0.dayofweek) if d0 is not None else 0,
        **contact_history,
    }


if __name__ == "__main__":
    demo = {"amount": 8400, "terms": 30, "disputed": 0, "paperless": 1,
            "month": 7, "dow": 2, "prior_count": 9, "prior_late_rate": 0.22,
            "prior_avg_late": 1.5, "prior_disp_rate": 0.05, "cc": 391}
    print("Selfridges-like invoice ->", score_features(demo))
