import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix, roc_curve
)

def train_models(X_train, X_test, y_train, y_test, feature_names):
    results = {}

    # --- Logistic Regression ---
    lr = LogisticRegression(max_iter=1000, random_state=42)
    lr.fit(X_train, y_train)
    lr_pred = lr.predict(X_test)
    lr_proba = lr.predict_proba(X_test)[:, 1]

    fpr_lr, tpr_lr, _ = roc_curve(y_test, lr_proba)
    cm_lr = confusion_matrix(y_test, lr_pred).tolist()

    # Feature importance via coefficients
    lr_importance = np.abs(lr.coef_[0])
    lr_importance = (lr_importance / lr_importance.sum()).tolist()

    results["logistic_regression"] = {
        "accuracy": round(accuracy_score(y_test, lr_pred), 4),
        "precision": round(precision_score(y_test, lr_pred, zero_division=0), 4),
        "recall": round(recall_score(y_test, lr_pred, zero_division=0), 4),
        "f1": round(f1_score(y_test, lr_pred, zero_division=0), 4),
        "roc_auc": round(roc_auc_score(y_test, lr_proba), 4),
        "confusion_matrix": cm_lr,
        "roc_curve": {
            "fpr": [round(x, 4) for x in fpr_lr.tolist()],
            "tpr": [round(x, 4) for x in tpr_lr.tolist()],
        },
        "feature_importance": [
            {"feature": f, "importance": round(i, 4)}
            for f, i in sorted(zip(feature_names, lr_importance), key=lambda x: -x[1])
        ],
    }

    # --- Random Forest ---
    rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    rf_pred = rf.predict(X_test)
    rf_proba = rf.predict_proba(X_test)[:, 1]

    fpr_rf, tpr_rf, _ = roc_curve(y_test, rf_proba)
    cm_rf = confusion_matrix(y_test, rf_pred).tolist()

    rf_importance = rf.feature_importances_.tolist()

    results["random_forest"] = {
        "accuracy": round(accuracy_score(y_test, rf_pred), 4),
        "precision": round(precision_score(y_test, rf_pred, zero_division=0), 4),
        "recall": round(recall_score(y_test, rf_pred, zero_division=0), 4),
        "f1": round(f1_score(y_test, rf_pred, zero_division=0), 4),
        "roc_auc": round(roc_auc_score(y_test, rf_proba), 4),
        "confusion_matrix": cm_rf,
        "roc_curve": {
            "fpr": [round(x, 4) for x in fpr_rf.tolist()],
            "tpr": [round(x, 4) for x in tpr_rf.tolist()],
        },
        "feature_importance": [
            {"feature": f, "importance": round(i, 4)}
            for f, i in sorted(zip(feature_names, rf_importance), key=lambda x: -x[1])
        ],
    }

    # Determine best model
    best = "random_forest" if (
        results["random_forest"]["roc_auc"] >= results["logistic_regression"]["roc_auc"]
    ) else "logistic_regression"
    results["best_model"] = best

    return results, lr, rf