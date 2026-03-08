import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split

TARGET_ALIASES = ["churn", "status", "exited", "left", "churned", "attrition"]

def detect_target_column(df: pd.DataFrame) -> str | None:
    for col in df.columns:
        if col.strip().lower() in TARGET_ALIASES:
            return col
    return None

def get_dataset_info(df: pd.DataFrame) -> dict:
    return {
        "total_rows": int(df.shape[0]),
        "total_columns": int(df.shape[1]),
        "columns": list(df.columns),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "missing_values": {col: int(val) for col, val in df.isnull().sum().items()},
        "suggested_target": detect_target_column(df),
        "sample": df.head(5).fillna("").to_dict(orient="records"),
    }

def preprocess(df: pd.DataFrame, target_col: str):
    df = df.copy()
    df.drop_duplicates(inplace=True)

    # Drop columns with >50% missing
    thresh = len(df) * 0.5
    df.dropna(thresh=thresh, axis=1, inplace=True)

    # Separate features and target
    y = df[target_col].copy()
    X = df.drop(columns=[target_col])

    # Encode target
    le_target = LabelEncoder()
    y_encoded = le_target.fit_transform(y.astype(str))

    # Identify column types
    categorical_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
    numerical_cols = X.select_dtypes(include=["number"]).columns.tolist()

    # Fill missing values
    for col in categorical_cols:
        X[col].fillna(X[col].mode()[0] if not X[col].mode().empty else "Unknown", inplace=True)
    for col in numerical_cols:
        X[col].fillna(X[col].median(), inplace=True)

    # Encode categoricals
    encoders = {}
    for col in categorical_cols:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))
        encoders[col] = le

    # Scale numericals
    scaler = StandardScaler()
    if numerical_cols:
        X[numerical_cols] = scaler.fit_transform(X[numerical_cols])

    feature_names = list(X.columns)
    X_train, X_test, y_train, y_test = train_test_split(
        X.values, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )

    return X_train, X_test, y_train, y_test, feature_names, scaler, encoders