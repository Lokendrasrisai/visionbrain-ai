
import joblib
import pandas as pd

from src.config import MODEL_PATH, PREDICTIONS_PATH

def predict_and_save(df: pd.DataFrame):
    artifact = joblib.load(MODEL_PATH)
    pipeline = artifact["pipeline"]

    feature_cols = artifact["numeric_features"] + artifact["categorical_features"]
    preds = pipeline.predict(df[feature_cols])
    out = df.copy()
    out["predicted_risk_class"] = preds

    if hasattr(pipeline.named_steps["model"], "predict_proba"):
        probas = pipeline.predict_proba(df[feature_cols])
        cls_index = {c: i for i, c in enumerate(pipeline.named_steps["model"].classes_)}
        out["pred_low_prob"] = probas[:, cls_index["Low"]]
        out["pred_medium_prob"] = probas[:, cls_index["Medium"]]
        out["pred_high_prob"] = probas[:, cls_index["High"]]

    out.to_csv(PREDICTIONS_PATH, index=False)
    return out
