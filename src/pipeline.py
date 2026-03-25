
from src.config import PROCESSED_DIR, OUTPUTS_DIR, MODELS_DIR, DATASET_PATH
from src.utils import ensure_dirs
from src.data_generation import generate_multimodal_dataset
from src.train import train_model
from src.predict import predict_and_save

def main():
    ensure_dirs([PROCESSED_DIR, OUTPUTS_DIR, MODELS_DIR])

    print("Step 1/4: Generating multimodal dataset...")
    df = generate_multimodal_dataset()
    df.to_csv(DATASET_PATH, index=False)
    print(f"Saved dataset to: {DATASET_PATH}")
    print(f"Samples: {len(df)}")

    print("Step 2/4: Training fused multimodal classifier...")
    acc, report, fi = train_model(df)
    print(f"Accuracy: {acc:.4f}")
    print(report)

    print("Step 3/4: Generating predictions...")
    pred_df = predict_and_save(df)
    print(f"Saved predictions for {len(pred_df)} samples.")

    print("Step 4/4: Top feature signals:")
    print(fi.head(10).to_string(index=False))

if __name__ == "__main__":
    main()
