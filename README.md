# 👗 VISAGE — Fashion Image Recommendation System

<div align="center">

![Python](https://img.shields.io/badge/Python-3.9+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-3.0-000000?style=for-the-badge&logo=flask&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-ResNet50-D00000?style=for-the-badge&logo=keras&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)

**An AI-powered fashion recommendation engine that finds visually similar clothing items using deep learning.**

[Features](#-features) • [Demo](#-demo) • [Tech Stack](#-tech-stack) • [Project Structure](#-project-structure) • [Setup](#-setup) • [API](#-api-reference)

</div>

---

## 📸 Demo

> Upload any fashion image → Get top 5 visually similar items instantly

| Upload Image | Recommendations |
|---|---|
| User uploads a shirt/shoe/dress | Top 5 similar items shown with similarity % |

---

## ✨ Features

- 🖼️ **Drag & Drop Upload** — Intuitive image upload with live preview
- 🤖 **ResNet50 Deep Learning** — Pretrained CNN extracts 2048-D visual feature vectors
- 🔍 **Cosine Similarity Search** — Fast and accurate similarity matching via scikit-learn
- 📊 **Similarity Score** — Each result shows a % match with animated progress bar
- ⚡ **Fast Inference** — Model loads once at startup, no cold starts per request
- 💾 **Pickle Storage** — Pre-computed features stored efficiently, no database needed
- 📱 **Responsive UI** — Works on desktop and mobile browsers
- 🎨 **Premium UI Design** — Editorial fashion aesthetic with smooth animations

---

## 🛠️ Tech Stack

| Layer | Technology | Purpose |
|---|---|---|
| **Backend** | Python + Flask | REST API & file serving |
| **ML Model** | TensorFlow / Keras + ResNet50 | Feature extraction (2048-D vectors) |
| **Similarity** | scikit-learn cosine_similarity | Finding top-K matches |
| **Frontend** | HTML + CSS + Vanilla JS | Drag-drop UI + dynamic results |
| **Storage** | Pickle (file-based) | Storing pre-computed feature vectors |
| **Image Processing** | Pillow + Keras preprocess_input | Resizing & normalizing images |

---

## 📁 Project Structure

```
fashion-recommender/
│
├── app.py                  # Flask backend — routes, similarity search, API
├── utils.py                # Shared helpers — model builder, feature extractor
├── extract_features.py     # One-time script — processes dataset images
├── requirements.txt        # All Python dependencies
├── .gitignore
├── README.md
│
├── templates/
│   └── index.html          # Full frontend UI (drag-drop, spinner, results grid)
│
├── static/
│   └── uploads/            # Uploaded query images (auto-created)
│
├── dataset/
│   └── images/             # ← ADD YOUR FASHION IMAGES HERE
│
└── model/
    ├── features.pkl        # Pre-computed ResNet50 vectors (auto-generated)
    └── filenames.pkl       # Corresponding file paths (auto-generated)
```

---

## ⚙️ How It Works

```
User uploads image
       │
       ▼
ResNet50 (ImageNet weights)
include_top=False, pooling='avg'
       │
       ▼
2048-dimensional feature vector
       │
       ▼
cosine_similarity vs all dataset vectors
       │
       ▼
Top-5 ranked results returned as JSON
       │
       ▼
Results displayed in UI with similarity %
```

### Why ResNet50?
- Pretrained on **1.2 million ImageNet images** — strong visual understanding out of the box
- `include_top=False` removes the classification head, keeping only rich visual features
- `pooling='avg'` produces a compact **2048-D flat vector** per image
- No fine-tuning needed — transfer learning works excellently for fashion similarity

---

## 🚀 Setup

### Prerequisites
- Python 3.9 or higher
- pip

### 1. Clone the repository

```bash
git clone https://github.com/shubhamRathod328/fashion-recommender.git
cd fashion-recommender
```

### 2. Create & activate virtual environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Mac / Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install flask
pip install tensorflow
pip install scikit-learn
pip install numpy
pip install Pillow
pip install tqdm
pip install werkzeug
```

### 4. Add fashion images to the dataset

```
dataset/images/
    shirt_001.jpg
    shoes_042.jpg
    dress_007.png
    ...
```

> **Recommended datasets:**
> - [Fashion Product Images (Kaggle)](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small)
> - [DeepFashion Dataset](http://mmlab.ie.cuhk.edu.hk/projects/DeepFashion.html)
> - Or add your own clothing images (minimum 10, recommended 100+)

### 5. Extract features (run once)

```bash
python extract_features.py
```

Output:
```
INFO  Found 100 images — starting feature extraction…
INFO  ResNet50 loaded with ImageNet weights.
Extracting: 100%|████████████████| 100/100 [02:14<00:00]
✅  100 feature vectors → model/features.pkl
✅  100 filenames       → model/filenames.pkl
Done! You can now start the server with: python app.py
```

> ⚠️ Re-run this script whenever you add new images to the dataset.

### 6. Start the server

```bash
python app.py
```

### 7. Open in browser

```
http://localhost:5000
```

---

## 📡 API Reference

### `POST /recommend`
Upload an image and get top-5 recommendations.

**Request:** `multipart/form-data`
| Field | Type | Description |
|---|---|---|
| `file` | image | JPG, PNG, or WEBP file (max 16MB) |

**Response:**
```json
{
  "uploaded_image": "/static/uploads/shirt.jpg",
  "total_searched": 100,
  "recommendations": [
    {
      "rank": 1,
      "image_url": "/dataset/images/similar_shirt.jpg",
      "filename": "similar_shirt.jpg",
      "similarity": 94.72
    },
    ...
  ]
}
```

### `GET /status`
Health check endpoint.

```json
{
  "status": "running",
  "dataset_loaded": true,
  "num_images": 100,
  "top_k": 5,
  "model": "ResNet50 (ImageNet)"
}
```

---

## 🔧 Configuration

Edit these values at the top of `app.py`:

| Variable | Default | Description |
|---|---|---|
| `TOP_K` | `5` | Number of recommendations returned |
| `MAX_CONTENT_LENGTH` | `16 MB` | Maximum upload file size |

---

## 🐛 Troubleshooting

| Problem | Solution |
|---|---|
| `ModuleNotFoundError: numpy` | Run `pip install numpy` with venv active |
| `Feature files not found` | Run `python extract_features.py` first |
| `No images found` | Add `.jpg` / `.png` files to `dataset/images/` |
| Port 5000 already in use | Change `port=5000` to `port=5001` in `app.py` |
| TensorFlow install fails | Try `pip install tensorflow-cpu` |
| Slow first load | Normal — ResNet50 loads once, all future requests are fast |

---

## 📦 Requirements

```
flask>=3.0.0
tensorflow>=2.15.0
scikit-learn>=1.4.0
numpy>=1.26.0
Pillow>=10.2.0
tqdm>=4.66.0
werkzeug>=3.0.0
```

---

## 🗺️ Roadmap

- [ ] Add FAISS for faster similarity search on large datasets (10,000+ images)
- [ ] Category filtering (shirts only, shoes only, etc.)
- [ ] Batch upload support
- [ ] Docker support for one-command deployment
- [ ] Fine-tune ResNet50 on fashion-specific dataset

---

## 📄 License

This project is licensed under the **MIT License** — free to use, modify, and distribute.

---

## 🙏 Acknowledgements

- [ResNet50](https://arxiv.org/abs/1512.03385) — He et al., 2015
- [Keras Applications](https://keras.io/api/applications/) — Pretrained model weights
- [scikit-learn](https://scikit-learn.org/) — Cosine similarity implementation
- [Fashion Product Images Dataset](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-dataset) — Kaggle

---

<div align="center">
  Made with ❤️ using Flask + TensorFlow + ResNet50
</div>