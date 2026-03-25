
# VisionBrain AI

VisionBrain AI is a portfolio-grade multimodal intelligence system that combines:
- satellite-style image features
- weather and environmental signals
- structured metadata
- a fused AI classifier for risk prediction
- a polished Streamlit dashboard for decision support

## What this project demonstrates
- multimodal AI system design
- feature fusion across image + text-like categorical + tabular metadata
- end-to-end ML pipeline
- interpretable decision support dashboard
- product-style presentation for geospatial risk analysis

## Run locally

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python -m src.pipeline
streamlit run app/streamlit_app.py
```

## Outputs
- `data/processed/multimodal_dataset.csv`
- `outputs/predictions.csv`
- `outputs/feature_importance.csv`
- `outputs/model_metrics.txt`
- `models/visionbrain_model.joblib`

## Product story

Input:
- satellite-style land patch
- rainfall
- temperature
- elevation
- urban density
- landcover class
- region metadata

Output:
- low / medium / high environmental risk
- fused risk score
- per-sample signal breakdown
