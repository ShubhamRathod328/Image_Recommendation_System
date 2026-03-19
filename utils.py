"""
utils.py
────────
Shared utility functions used by both app.py and extract_features.py.
Keeps code DRY and easier to test independently.
"""

import os
import numpy as np
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input
from tensorflow.keras.preprocessing import image
from tensorflow.keras.models import Model


# ──────────────────────────────────────────────
# Model Builder
# ──────────────────────────────────────────────
def build_feature_extractor() -> Model:
    """
    Build and return a ResNet50-based feature extractor.

    - include_top=False  → removes the 1000-class softmax head
    - pooling='avg'      → global average pooling → flat 2048-D vector
    - weights='imagenet' → pretrained on ImageNet (no fine-tuning needed)
    """
    base = ResNet50(weights='imagenet', include_top=False, pooling='avg')
    model = Model(inputs=base.input, outputs=base.output)
    return model


# ──────────────────────────────────────────────
# Single-Image Feature Extraction
# ──────────────────────────────────────────────
def extract_features_from_path(img_path: str, model: Model) -> np.ndarray:
    """
    Load an image from disk, preprocess it, run it through the model,
    and return a flat 2048-D numpy feature vector.

    Args:
        img_path: Absolute path to the image file.
        model:    A compiled Keras Model (output shape: (None, 2048)).

    Returns:
        1-D numpy array of shape (2048,).
    """
    img = image.load_img(img_path, target_size=(224, 224))  # Resize to ResNet input
    arr = image.img_to_array(img)                           # HWC float32 array
    arr = np.expand_dims(arr, axis=0)                       # Add batch dim → (1,224,224,3)
    arr = preprocess_input(arr)                             # ResNet50 normalisation
    features = model.predict(arr, verbose=0)                # → (1, 2048)
    return features.flatten()                               # → (2048,)


# ──────────────────────────────────────────────
# File Validation
# ──────────────────────────────────────────────
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'webp'}

def allowed_file(filename: str) -> bool:
    """Return True if the file extension is in the allowed set."""
    return (
        '.' in filename
        and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS
    )


# ──────────────────────────────────────────────
# Directory Bootstrap
# ──────────────────────────────────────────────
def ensure_dirs(*paths: str) -> None:
    """Create directories if they don't already exist."""
    for path in paths:
        os.makedirs(path, exist_ok=True)