"""Sample browsing for the two demo modes."""
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from config.model_config import PREPROC_OUT, RAW_DATASET, DEMO_ROOT
from src.preprocessing import load_rgb

VIGIA_DIR = DEMO_ROOT / "sample_images" / "vigia_external"
IMG_EXT = (".jpg", ".jpeg", ".png")


def research_samples(split="test"):
    """Rows of the GuidedSAM-Plume preprocessing metadata (empty DataFrame if the project data is absent)."""
    p = PREPROC_OUT / "metadata" / f"{split}_metadata_v2.csv"
    if not p.exists():
        return pd.DataFrame()
    df = pd.read_csv(p, dtype={"frame_id": str})
    df["sample_id"] = df["sequence"] + " / " + df["frame_id"]
    return df


def load_research_sample(row):
    """-> (original RGB at raw resolution, GT mask at 512x512 letterboxed (bool), is_empty, source note).
    The raw frame is used when the raw dataset folder exists (exact pipeline: raw -> letterbox -> normalise);
    otherwise the already-letterboxed PNG written by notebook 03 is used."""
    raw = RAW_DATASET / row["source_image_path"]
    gt = np.asarray(Image.open(PREPROC_OUT / row["output_manual_mask_path"]).convert("L")) > 127
    if raw.exists():
        return load_rgb(raw), gt, bool(row["is_empty"]), "raw frame"
    return load_rgb(PREPROC_OUT / row["output_image_path"]), gt, bool(row["is_empty"]), "preprocessed 512x512 PNG (raw dataset not found)"


def vigia_local_images():
    return sorted(p for p in VIGIA_DIR.glob("*") if p.suffix.lower() in IMG_EXT) if VIGIA_DIR.exists() else []
