
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.config import MODEL_PATH, FEATURE_IMPORTANCE_PATH, METRICS_PATH, RANDOM_STATE

TARGET = "risk_class"

NUMERIC_FEATURES = [
    "rainfall", "temperature", "elevation", "urban_density",
    "vegetation_index", "slope", "infrastructure_proximity",
    "img_mean", "img_std", "img_min", "img_max",
    "q1_mean", "q2_mean", "q3_mean", "q4_mean",
    "edge_v", "edge_h", "texture_score", "bright_ratio", "dark_ratio"
]

CATEGORICAL_FEATURES = ["landcover", "region"]

def train_model(df: pd.DataFrame):
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
            ("num", "passthrough", NUMERIC_FEATURES),
        ]
    )

    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=12,
        min_samples_split=6,
        min_samples_leaf=3,
        random_state=RANDOM_STATE
    )

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_test)
    acc = accuracy_score(y_test, preds)
    report = classification_report(y_test, preds)

    feature_names = list(
        pipeline.named_steps["preprocessor"].get_feature_names_out()
    )
    importances = pipeline.named_steps["model"].feature_importances_

    fi = pd.DataFrame({
        "feature": feature_names,
        "importance": importances
    }).sort_values("importance", ascending=False)

    fi.to_csv(FEATURE_IMPORTANCE_PATH, index=False)

    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        f.write(f"Accuracy: {acc:.4f}\n\n")
        f.write(report)

    joblib.dump(
        {
            "pipeline": pipeline,
            "feature_names": feature_names,
            "numeric_features": NUMERIC_FEATURES,
            "categorical_features": CATEGORICAL_FEATURES
        },
        MODEL_PATH
    )

    return acc, report, fi
