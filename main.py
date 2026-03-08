from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pandas as pd
import numpy as np
import io
import json

from data_processor import get_dataset_info, preprocess
from model_trainer import train_models
from recommender import get_recommendations

app = FastAPI(title="Telecom Churn API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory store (replace with DB in production)
store = {}

@app.get("/")
def root():
    return {"message": "Telecom Churn Prediction API is running."}

@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    """Upload CSV or Excel file and return dataset info."""
    content = await file.read()
    try:
        if file.filename.endswith(".csv"):
            df = pd.read_csv(io.BytesIO(content))
        else:
            df = pd.read_excel(io.BytesIO(content))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Could not parse file: {str(e)}")

    store["df"] = df
    info = get_dataset_info(df)
    return {"status": "success", "info": info}

class TrainRequest(BaseModel):
    target_column: str

@app.post("/train")
def train(req: TrainRequest):
    """Preprocess data and train both models."""
    if "df" not in store:
        raise HTTPException(status_code=400, detail="No dataset uploaded yet.")

    df = store["df"]
    if req.target_column not in df.columns:
        raise HTTPException(status_code=400, detail="Target column not found.")

    try:
        X_train, X_test, y_train, y_test, feature_names, scaler, encoders = preprocess(
            df, req.target_column
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Preprocessing failed: {str(e)}")

    store["feature_names"] = feature_names
    store["X_test"] = X_test
    store["y_test"] = y_test

    results, lr_model, rf_model = train_models(X_train, X_test, y_train, y_test, feature_names)
    store["lr_model"] = lr_model
    store["rf_model"] = rf_model
    store["results"] = results

    # Compute churn rates for business impact
    df_copy = df.copy()
    target_vals = df_copy[req.target_column].astype(str).str.lower()
    churn_map = {"1": 1, "yes": 1, "true": 1, "1.0": 1, "exited": 1, "left": 1}
    df_copy["_churn_binary"] = target_vals.map(churn_map).fillna(0).astype(int)

    total = len(df_copy)
    churned = int(df_copy["_churn_binary"].sum())
    churn_rate = round(churned / total * 100, 2)

    # Try to estimate revenue (look for any revenue/charge column)
    avg_revenue = 0
    for col in df_copy.columns:
        if any(k in col.lower() for k in ["charge", "monthly", "revenue", "fee", "bill"]):
            try:
                avg_revenue = float(df_copy[col].mean())
                break
            except:
                pass

    revenue_loss = round(churned * avg_revenue * 12, 2)
    retention_rate = 0.35
    revenue_saved = round(revenue_loss * retention_rate, 2)

    store["business_impact"] = {
        "total_customers": total,
        "churned_customers": churned,
        "churn_rate": churn_rate,
        "avg_monthly_revenue": round(avg_revenue, 2),
        "estimated_revenue_loss": revenue_loss,
        "revenue_saved_after_campaign": revenue_saved,
    }

    return {
        "status": "success",
        "results": results,
        "feature_names": feature_names,
        "business_impact": store["business_impact"],
    }

@app.get("/business-impact")
def business_impact():
    if "business_impact" not in store:
        raise HTTPException(status_code=400, detail="Train a model first.")
    return store["business_impact"]

class CustomerRequest(BaseModel):
    customer_index: int

@app.post("/predict-customer")
def predict_customer(req: CustomerRequest):
    """Predict churn for a specific customer by dataset row index."""
    if "rf_model" not in store:
        raise HTTPException(status_code=400, detail="Train a model first.")

    df = store["df"]
    if req.customer_index >= len(df) or req.customer_index < 0:
        raise HTTPException(status_code=404, detail="Customer index out of range.")

    best_model_key = store["results"]["best_model"]
    model = store["rf_model"] if best_model_key == "random_forest" else store["lr_model"]
    feature_names = store["feature_names"]

    # Use test set representation
    X_test = store["X_test"]
    idx = req.customer_index % len(X_test)
    x = X_test[idx].reshape(1, -1)

    proba = float(model.predict_proba(x)[0][1])

    # Feature importances
    if best_model_key == "random_forest":
        importances = store["rf_model"].feature_importances_
    else:
        importances = np.abs(store["lr_model"].coef_[0])
        importances = importances / importances.sum()

    top_idx = np.argsort(importances)[::-1][:3]
    top_features = [feature_names[i] for i in top_idx]

    recommendations = get_recommendations(top_features, proba)

    return {
        "customer_index": req.customer_index,
        "churn_probability": round(proba * 100, 2),
        "top_causes": top_features,
        "recommendations": recommendations,
        "risk_level": "High" if proba > 0.6 else ("Medium" if proba > 0.3 else "Low"),
    }


@app.get("/retention-overview")
def retention_overview():
    """Predict churn for all test-set customers and segment by risk."""
    if "rf_model" not in store or "results" not in store:
        raise HTTPException(status_code=400, detail="Train a model first.")

    best_model_key = store["results"]["best_model"]
    model = store["rf_model"] if best_model_key == "random_forest" else store["lr_model"]
    feature_names = store["feature_names"]
    X_test = store["X_test"]

    # Feature importances
    if best_model_key == "random_forest":
        importances = model.feature_importances_
    else:
        importances = np.abs(model.coef_[0])
        importances = importances / importances.sum()

    probas = model.predict_proba(X_test)[:, 1]

    customers = []
    for i, p in enumerate(probas):
        prob_pct = round(float(p) * 100, 2)
        risk = "High" if p > 0.6 else ("Medium" if p > 0.3 else "Low")

        # Per-customer top cause
        top_idx = np.argsort(importances)[::-1][:1]
        top_cause = feature_names[top_idx[0]]

        if prob_pct > 30:
            customers.append({
                "index": i,
                "churn_probability": prob_pct,
                "risk_level": risk,
                "top_cause": top_cause,
            })

    high = [c for c in customers if c["risk_level"] == "High"]
    medium = [c for c in customers if c["risk_level"] == "Medium"]
    low_risk = [c for c in probas if 0.3 >= c > 0.15]

    # Revenue estimates
    bi = store.get("business_impact", {})
    avg_rev = bi.get("avg_monthly_revenue", 0)
    campaign_cost_per_customer = 25  # estimated outreach cost

    return {
        "segments": {
            "high": {"count": len(high), "percentage": round(len(high) / len(probas) * 100, 1)},
            "medium": {"count": len(medium), "percentage": round(len(medium) / len(probas) * 100, 1)},
            "low": {"count": len(low_risk), "percentage": round(len(low_risk) / len(probas) * 100, 1)},
        },
        "at_risk_customers": sorted(customers, key=lambda x: -x["churn_probability"])[:100],
        "total_test_customers": len(probas),
        "total_at_risk": len(customers),
        "campaign_cost_estimate": round(len(customers) * campaign_cost_per_customer, 2),
        "avg_monthly_revenue": avg_rev,
    }


@app.get("/churn-causes")
def churn_causes():
    """Aggregate churn cause analysis from feature importances."""
    if "rf_model" not in store or "results" not in store:
        raise HTTPException(status_code=400, detail="Train a model first.")

    best_model_key = store["results"]["best_model"]
    model = store["rf_model"] if best_model_key == "random_forest" else store["lr_model"]
    feature_names = store["feature_names"]
    X_test = store["X_test"]

    # Feature importances
    if best_model_key == "random_forest":
        importances = model.feature_importances_
    else:
        importances = np.abs(model.coef_[0])
        importances = importances / importances.sum()

    probas = model.predict_proba(X_test)[:, 1]

    # Category detection keywords
    categories = {
        "Pricing": ["charge", "monthly", "fee", "bill", "cost", "price", "amount"],
        "Contract": ["contract", "tenure", "term", "subscription", "plan"],
        "Support": ["complaint", "call", "support", "service", "issue", "ticket"],
        "Usage": ["usage", "data", "internet", "gb", "bandwidth", "minutes"],
        "Loyalty": ["tenure", "months", "years", "duration", "age", "since"],
    }

    def detect_category(feat_name):
        fn = feat_name.lower()
        for cat, keywords in categories.items():
            if any(k in fn for k in keywords):
                return cat
        return "Other"

    # Count per-feature how many at-risk customers are affected
    at_risk_mask = probas > 0.3
    at_risk_X = X_test[at_risk_mask]
    total_at_risk = int(at_risk_mask.sum())

    causes = []
    sorted_idx = np.argsort(importances)[::-1]
    for i in sorted_idx[:12]:
        feat = feature_names[i]
        imp = float(importances[i])
        category = detect_category(feat)

        # Count customers where this feature has above-median values
        if total_at_risk > 0:
            median_val = float(np.median(X_test[:, i]))
            affected = int(np.sum(at_risk_X[:, i] > median_val))
        else:
            affected = 0

        causes.append({
            "feature": feat,
            "importance": round(imp, 4),
            "importance_pct": round(imp * 100, 2),
            "category": category,
            "affected_customers": affected,
            "affected_pct": round(affected / max(total_at_risk, 1) * 100, 1),
        })

    # Aggregate by category
    cat_summary = {}
    for c in causes:
        cat = c["category"]
        if cat not in cat_summary:
            cat_summary[cat] = {"category": cat, "total_importance": 0, "feature_count": 0, "affected_customers": 0}
        cat_summary[cat]["total_importance"] += c["importance"]
        cat_summary[cat]["feature_count"] += 1
        cat_summary[cat]["affected_customers"] = max(cat_summary[cat]["affected_customers"], c["affected_customers"])

    cat_list = sorted(cat_summary.values(), key=lambda x: -x["total_importance"])
    for item in cat_list:
        item["total_importance"] = round(item["total_importance"], 4)
        item["importance_pct"] = round(item["total_importance"] * 100, 2)

    return {
        "top_causes": causes,
        "category_summary": cat_list,
        "total_at_risk": total_at_risk,
    }