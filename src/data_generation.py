
import numpy as np
import pandas as pd

from src.config import N_SAMPLES, IMAGE_SIZE, RANDOM_STATE

rng = np.random.default_rng(RANDOM_STATE)

LANDCOVER = ["urban", "forest", "agriculture", "water", "barren"]
REGIONS = ["north", "south", "east", "west", "central"]

def _make_patch(kind: str):
    img = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=float)

    if kind == "urban":
        img += rng.normal(0.68, 0.10, size=img.shape)
        for _ in range(8):
            x, y = rng.integers(0, IMAGE_SIZE - 3, size=2)
            img[x:x+2, y:y+2] += 0.18
    elif kind == "forest":
        img += rng.normal(0.42, 0.09, size=img.shape)
        for _ in range(10):
            x, y = rng.integers(0, IMAGE_SIZE - 2, size=2)
            img[x, y] += 0.25
    elif kind == "agriculture":
        img += rng.normal(0.52, 0.07, size=img.shape)
        img[::3, :] += 0.10
    elif kind == "water":
        img += rng.normal(0.24, 0.06, size=img.shape)
        img[:, IMAGE_SIZE//3:IMAGE_SIZE//3+2] -= 0.06
    elif kind == "barren":
        img += rng.normal(0.58, 0.05, size=img.shape)
        img[::4, ::4] += 0.04

    return np.clip(img, 0.0, 1.0)

def _image_features(img):
    q1 = img[: IMAGE_SIZE // 2, : IMAGE_SIZE // 2].mean()
    q2 = img[: IMAGE_SIZE // 2, IMAGE_SIZE // 2 :].mean()
    q3 = img[IMAGE_SIZE // 2 :, : IMAGE_SIZE // 2].mean()
    q4 = img[IMAGE_SIZE // 2 :, IMAGE_SIZE // 2 :].mean()

    edge_v = np.abs(np.diff(img, axis=1)).mean()
    edge_h = np.abs(np.diff(img, axis=0)).mean()
    texture = img.std()
    bright_ratio = (img > 0.7).mean()
    dark_ratio = (img < 0.3).mean()
    return {
        "img_mean": float(img.mean()),
        "img_std": float(img.std()),
        "img_min": float(img.min()),
        "img_max": float(img.max()),
        "q1_mean": float(q1),
        "q2_mean": float(q2),
        "q3_mean": float(q3),
        "q4_mean": float(q4),
        "edge_v": float(edge_v),
        "edge_h": float(edge_h),
        "texture_score": float(texture),
        "bright_ratio": float(bright_ratio),
        "dark_ratio": float(dark_ratio),
    }

def generate_multimodal_dataset():
    rows = []

    for i in range(N_SAMPLES):
        landcover = rng.choice(LANDCOVER, p=[0.24, 0.23, 0.24, 0.12, 0.17])
        region = rng.choice(REGIONS)

        rainfall = float(np.clip(rng.normal(70, 22), 10, 140))
        temperature = float(np.clip(rng.normal(28, 7), 5, 46))
        elevation = float(np.clip(rng.normal(350, 220), 5, 1200))
        urban_density = float(np.clip(rng.beta(2.4, 2.0), 0, 1))
        vegetation_index = float(np.clip(rng.normal(0.45, 0.2), 0, 1))
        slope = float(np.clip(rng.normal(9, 5), 0, 30))
        infrastructure_proximity = float(np.clip(rng.beta(2, 2), 0, 1))

        patch = _make_patch(landcover)
        img_feats = _image_features(patch)

        landcover_weight = {
            "urban": 0.85,
            "forest": 0.35,
            "agriculture": 0.55,
            "water": 0.78,
            "barren": 0.66
        }[landcover]

        region_weight = {
            "north": 0.55,
            "south": 0.70,
            "east": 0.60,
            "west": 0.52,
            "central": 0.74
        }[region]

        risk_score = (
            0.24 * rainfall / 140 +
            0.12 * temperature / 46 +
            0.10 * urban_density +
            0.10 * infrastructure_proximity +
            0.09 * slope / 30 +
            0.10 * landcover_weight +
            0.08 * region_weight +
            0.10 * img_feats["bright_ratio"] +
            0.04 * img_feats["edge_v"] * 5 +
            0.03 * img_feats["edge_h"] * 5 -
            0.10 * vegetation_index +
            0.10 * (1 - min(elevation / 1200, 1))
        )

        risk_score = float(np.clip(risk_score + rng.normal(0, 0.035), 0, 1))

        if risk_score < 0.42:
            risk_class = "Low"
        elif risk_score < 0.64:
            risk_class = "Medium"
        else:
            risk_class = "High"

        row = {
            "sample_id": f"S{i+1:04d}",
            "landcover": landcover,
            "region": region,
            "rainfall": round(rainfall, 3),
            "temperature": round(temperature, 3),
            "elevation": round(elevation, 3),
            "urban_density": round(urban_density, 4),
            "vegetation_index": round(vegetation_index, 4),
            "slope": round(slope, 3),
            "infrastructure_proximity": round(infrastructure_proximity, 4),
            "risk_score": round(risk_score, 4),
            "risk_class": risk_class,
        }
        row.update({k: round(v, 4) for k, v in img_feats.items()})
        rows.append(row)

    return pd.DataFrame(rows)
