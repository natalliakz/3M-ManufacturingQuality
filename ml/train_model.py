"""
Train defect prediction model for manufacturing quality analytics.

Predicts likelihood of quality issues based on production parameters.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report
import joblib
import json
from pathlib import Path


def load_data():
    """Load quality records data."""
    data_path = Path(__file__).parent.parent / "data" / "quality_records.csv"
    return pd.read_csv(data_path)


def prepare_features(df):
    """Prepare features for model training."""
    features = df[[
        "category", "facility", "region", "automation_level",
        "batch_size", "cycle_time_minutes", "temperature_celsius",
        "humidity_percent", "operator_shift"
    ]].copy()

    # Encode categorical variables
    encoders = {}
    categorical_cols = ["category", "facility", "region", "automation_level"]

    for col in categorical_cols:
        le = LabelEncoder()
        features[col] = le.fit_transform(features[col])
        encoders[col] = le

    return features, encoders


def train_model(X, y):
    """Train Random Forest classifier."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Train model
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        min_samples_split=5,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train_scaled, y_train)

    # Evaluate
    y_pred = model.predict(X_test_scaled)
    y_proba = model.predict_proba(X_test_scaled)[:, 1]

    metrics = {
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "roc_auc": round(roc_auc_score(y_test, y_proba), 4),
        "train_samples": len(X_train),
        "test_samples": len(X_test),
        "defect_rate_train": round(y_train.mean(), 4),
        "defect_rate_test": round(y_test.mean(), 4),
    }

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["No Defect", "Defect"]))

    return model, scaler, metrics, X.columns.tolist()


def get_feature_importance(model, feature_names):
    """Extract feature importance."""
    importance = pd.DataFrame({
        "feature": feature_names,
        "importance": model.feature_importances_
    }).sort_values("importance", ascending=False)

    return importance.to_dict("records")


if __name__ == "__main__":
    output_dir = Path(__file__).parent

    print("Loading data...")
    df = load_data()
    print(f"  Loaded {len(df)} records")

    print("Preparing features...")
    X, encoders = prepare_features(df)
    y = df["has_defect"].astype(int)

    print("Training model...")
    model, scaler, metrics, feature_names = train_model(X, y)

    print("\nModel Performance:")
    print(f"  Accuracy: {metrics['accuracy']:.1%}")
    print(f"  ROC-AUC:  {metrics['roc_auc']:.3f}")

    # Feature importance
    importance = get_feature_importance(model, feature_names)
    print("\nTop Feature Importance:")
    for feat in importance[:5]:
        print(f"  {feat['feature']}: {feat['importance']:.3f}")

    # Save artifacts
    print("\nSaving model artifacts...")
    joblib.dump(model, output_dir / "defect_model.joblib")
    joblib.dump(scaler, output_dir / "scaler.joblib")
    joblib.dump(encoders, output_dir / "encoders.joblib")

    metadata = {
        "model_type": "RandomForestClassifier",
        "target": "has_defect",
        "features": feature_names,
        "metrics": metrics,
        "feature_importance": importance,
        "trained_at": pd.Timestamp.now().isoformat(),
    }

    with open(output_dir / "model_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print("Training complete!")
