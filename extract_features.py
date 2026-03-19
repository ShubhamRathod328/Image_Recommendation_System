"""
extract_features.py
───────────────────
Pre-computes and saves ResNet50 feature vectors for every image
in /dataset/images.  Run this ONCE before starting the Flask server,
and re-run whenever you add new images to the dataset.

Usage:
    python extract_features.py
"""

import os
import pickle
import logging
import numpy as np
from tqdm import tqdm

# Shared helpers — same model & preprocessing used in app.py
from utils import build_feature_extractor, extract_features_from_path, ensure_dirs

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s  %(levelname)-8s  %(message)s'
)
logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────
BASE_DIR       = os.path.dirname(os.path.abspath(__file__))
DATASET_FOLDER = os.path.join(BASE_DIR, 'dataset', 'images')
MODEL_FOLDER   = os.path.join(BASE_DIR, 'model')
FEATURES_PATH  = os.path.join(MODEL_FOLDER, 'features.pkl')
FILENAMES_PATH = os.path.join(MODEL_FOLDER, 'filenames.pkl')
SUPPORTED_EXTS = {'.jpg', '.jpeg', '.png', '.webp'}

ensure_dirs(MODEL_FOLDER, DATASET_FOLDER)

# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────
def main():
    # Collect all supported image paths
    if not os.path.isdir(DATASET_FOLDER):
        logger.error(f"Dataset folder not found: {DATASET_FOLDER}")
        logger.error("Create 'dataset/images/' and add fashion images, then re-run.")
        return

    image_paths = sorted([
        os.path.join(DATASET_FOLDER, f)
        for f in os.listdir(DATASET_FOLDER)
        if os.path.splitext(f)[1].lower() in SUPPORTED_EXTS
    ])

    if not image_paths:
        logger.error(
            "No images found in dataset/images/. "
            "Add .jpg / .jpeg / .png / .webp files and retry."
        )
        return

    logger.info(f"Found {len(image_paths)} images — starting feature extraction…")

    # Build model once; reuse for all images
    model = build_feature_extractor()
    logger.info("ResNet50 loaded with ImageNet weights.")

    features  = []
    filenames = []
    errors    = []

    for img_path in tqdm(image_paths, desc="Extracting", unit="img"):
        try:
            vec = extract_features_from_path(img_path, model)   # (2048,)
            features.append(vec)
            filenames.append(img_path)
        except Exception as exc:
            logger.warning(f"Skipping {os.path.basename(img_path)}: {exc}")
            errors.append(img_path)

    if not features:
        logger.error("No features extracted — check that your images are valid.")
        return

    # ── Persist to disk ──────────────────────────────
    with open(FEATURES_PATH,  'wb') as f:
        pickle.dump(features, f, protocol=pickle.HIGHEST_PROTOCOL)

    with open(FILENAMES_PATH, 'wb') as f:
        pickle.dump(filenames, f, protocol=pickle.HIGHEST_PROTOCOL)

    logger.info(f"✅  {len(features)} feature vectors → {FEATURES_PATH}")
    logger.info(f"✅  {len(filenames)} filenames      → {FILENAMES_PATH}")

    if errors:
        logger.warning(f"⚠   Skipped {len(errors)} file(s) due to errors.")

    logger.info("Done! You can now start the server with: python app.py")


if __name__ == '__main__':
    main()