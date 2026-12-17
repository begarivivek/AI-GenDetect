# AI-GenDetect: AI-Generated Image Detection using Deep Learning & Explainable AI

An end-to-end web application that detects whether an image is **real** or **AI-generated**, paired with **Grad-CAM visual heatmaps** to highlight the regions that influenced the model's prediction.

---

## Features
- **Multi-Model Benchmarking:** Compares Baseline CNN, ResNet50, and EfficientNet-B0 architectures on the **CIFAKE** dataset.
- **Explainable AI (Grad-CAM):** Generates side-by-side visual heatmaps so users can inspect which image artifacts drove the classification.
- **Interactive Web Dashboard:** View prediction confidence bars, confusion matrices, ROC curves, per-generator accuracy, and training history.
- **Prediction History:** Stores past predictions and analytics using SQLite.

---

## Performance Highlights
| Metric | Value |
| :--- | :--- |
| **Dataset** | CIFAKE |
| **Accuracy** | 97.09% |
| **F1-Score** | 0.9714 |

*(Detailed plots and CSV summaries are available in the `evaluation_results/` folder.)*

---

## Tech Stack
- **Machine Learning:** Python, PyTorch, Grad-CAM
- **Backend:** FastAPI, REST APIs, SQLite
- **Frontend:** React.js, Tailwind CSS, Vite

---

## Project Structure
```text
AI-GenDetect/
├── ai_model/            # Model definitions (Baseline CNN, ResNet50, EfficientNet-B0), training, inference, Grad-CAM
├── backend/             # FastAPI server, API routes, services, SQLite database layer
├── evaluation_results/  # Confusion matrices, ROC/training curves, summary metrics
├── frontend/            # React + Tailwind CSS dashboard UI
├── notebooks/           # Google Colab training notebook
└── scripts/             # Evaluation, visualization, and API testing scripts
```

---

## Getting Started

> **Note:** Large raw datasets (`CIFAKE`) and trained model weight files (`.pth`) are excluded from this repository via `.gitignore`. You can train or export weights using `notebooks/train_on_colab.ipynb`.

### 1. Backend Setup
```bash
cd backend
pip install -r requirements.txt
python run.py
```

### 2. Frontend Setup
```bash
cd frontend
npm install
npm run dev
```

---

## Team
Developed as a 3-member B.Tech Information Technology final-year major project at **Sreenidhi Institute of Science and Technology (JNTUH), Hyderabad**.
