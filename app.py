"""
app.py
──────
Fashion Image Recommendation System — Flask Backend

Flow:
  1. User POSTs an image to /recommend
  2. ResNet50 extracts a 2048-D feature vector from the upload
  3. Cosine similarity ranks all pre-computed dataset vectors
  4. Top-5 matches are returned as JSON and rendered by the UI
"""

import os
import pickle
import logging
import numpy as np

from flask import Flask, request, jsonify, render_template, send_from_directory
from werkzeug.utils import secure_filename
from sklearn.metrics.pairwise import cosine_similarity

# Local helpers (shared with extract_features.py)
from utils import build_feature_extractor, extract_features_from_path, allowed_file, ensure_dirs

# ──────────────────────────────────────────────────────────────
# Logging
# ──────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s  %(levelname)-8s  %(message)s'
)
logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────────────────────
BASE_DIR       = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER  = os.path.join(BASE_DIR, 'static',  'uploads')
DATASET_FOLDER = os.path.join(BASE_DIR, 'dataset', 'images')
MODEL_FOLDER   = os.path.join(BASE_DIR, 'model')
FEATURES_PATH  = os.path.join(MODEL_FOLDER, 'features.pkl')
FILENAMES_PATH = os.path.join(MODEL_FOLDER, 'filenames.pkl')

ensure_dirs(UPLOAD_FOLDER, DATASET_FOLDER, MODEL_FOLDER)

# ──────────────────────────────────────────────────────────────
# Flask App
# ──────────────────────────────────────────────────────────────
app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024   # 16 MB hard limit

TOP_K = 5   # How many recommendations to return

# ──────────────────────────────────────────────────────────────
# Load ResNet50 at startup (once — avoids per-request cold starts)
# ──────────────────────────────────────────────────────────────
logger.info("Loading ResNet50 feature extractor…")
feature_extractor = build_feature_extractor()
logger.info("ResNet50 ready.")

# ──────────────────────────────────────────────────────────────
# Load Pre-computed Dataset Features
# ──────────────────────────────────────────────────────────────
def load_dataset_features():
    """
    Load the pickled feature matrix and filename list produced by
    extract_features.py.  Returns (None, None) if files don't exist yet.
    """
    if not os.path.exists(FEATURES_PATH) or not os.path.exists(FILENAMES_PATH):
        logger.warning(
            "Feature files not found — run `python extract_features.py` first."
        )
        return None, None

    with open(FEATURES_PATH,  'rb') as f:
        features  = pickle.load(f)   # list of 2048-D np.ndarrays
    with open(FILENAMES_PATH, 'rb') as f:
        filenames = pickle.load(f)   # list of absolute image paths

    arr = np.array(features)         # shape: (N, 2048)
    logger.info(f"Dataset loaded: {arr.shape[0]} images, {arr.shape[1]}-D vectors.")
    return arr, filenames

dataset_features, dataset_filenames = load_dataset_features()

# ──────────────────────────────────────────────────────────────
# Similarity Search
# ──────────────────────────────────────────────────────────────
def find_top_k(query_vec: np.ndarray, k: int = TOP_K):
    """
    Compute cosine similarity between query_vec and every row in
    dataset_features, then return the top-k indices and scores.

    Args:
        query_vec : 1-D array of shape (2048,)
        k         : number of results

    Returns:
        (list[int], list[float]) — sorted indices and similarity scores
    """
    scores      = cosine_similarity([query_vec], dataset_features)[0]   # shape (N,)
    top_indices = np.argsort(scores)[::-1][:k]
    top_scores  = scores[top_indices]
    return top_indices.tolist(), top_scores.tolist()

# ──────────────────────────────────────────────────────────────
# Routes
# ──────────────────────────────────────────────────────────────
@app.route('/')
def index():
    """Serve the main single-page UI."""
    return render_template('index.html')


@app.route('/recommend', methods=['POST'])
def recommend():
    """
    POST /recommend
    ───────────────
    Expects: multipart/form-data with field 'file' (image)
    Returns: JSON with uploaded_image path and top-K recommendations
    """
    # ── Validate request ──────────────────────────
    if 'file' not in request.files:
        return jsonify({'error': 'No file field in request.'}), 400

    file = request.files['file']

    if file.filename == '':
        return jsonify({'error': 'No file selected.'}), 400

    if not allowed_file(file.filename):
        return jsonify({
            'error': 'Unsupported file type. Please upload a JPG, PNG, or WEBP image.'
        }), 415

    # ── Save upload ───────────────────────────────
    filename  = secure_filename(file.filename)
    save_path = os.path.join(UPLOAD_FOLDER, filename)
    file.save(save_path)
    logger.info(f"Upload saved → {save_path}")

    # ── Feature extraction ────────────────────────
    try:
        query_vec = extract_features_from_path(save_path, feature_extractor)
    except Exception as exc:
        logger.error(f"Feature extraction failed: {exc}")
        return jsonify({'error': f'Could not process image: {exc}'}), 500

    # ── Dataset check ─────────────────────────────
    if dataset_features is None:
        return jsonify({
            'error': (
                'Dataset features not found. '
                'Please run `python extract_features.py` and restart the server.'
            ),
            'uploaded_image': f'/static/uploads/{filename}'
        }), 503

    # ── Similarity search ─────────────────────────
    try:
        top_indices, top_scores = find_top_k(query_vec)
    except Exception as exc:
        logger.error(f"Similarity search failed: {exc}")
        return jsonify({'error': f'Similarity search error: {exc}'}), 500

    # ── Build response ────────────────────────────
    recommendations = []
    for rank, (idx, score) in enumerate(zip(top_indices, top_scores), start=1):
        img_filename = os.path.basename(dataset_filenames[idx])
        recommendations.append({
            'rank':       rank,
            'image_url':  f'/dataset/images/{img_filename}',
            'filename':   img_filename,
            'similarity': round(float(score) * 100, 2),   # 0–100 %
        })
        logger.info(f"  #{rank}  {img_filename}  ({score:.4f})")

    return jsonify({
        'uploaded_image':  f'/static/uploads/{filename}',
        'recommendations': recommendations,
        'total_searched':  len(dataset_filenames),
    })


@app.route('/dataset/images/<path:filename>')
def serve_dataset_image(filename):
    """Serve images from the dataset folder."""
    return send_from_directory(DATASET_FOLDER, filename)


@app.route('/status')
def status():
    """
    GET /status — Quick health-check, useful for monitoring.
    """
    return jsonify({
        'status':         'running',
        'dataset_loaded': dataset_features is not None,
        'num_images':     len(dataset_filenames) if dataset_filenames else 0,
        'top_k':          TOP_K,
        'model':          'ResNet50 (ImageNet)',
    })

# ──────────────────────────────────────────────────────────────
# Entry Point
# ──────────────────────────────────────────────────────────────
if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)