# FakeDetect

A web app that checks whether an image is AI-generated or a real photograph. The classifier is a ResNet18 fine-tuned from ImageNet weights, and around the prediction the app adds some basic image forensics: EXIF data, image statistics, file hashes, JPEG/ELA checks, a Grad-CAM heatmap and a downloadable PDF report.

Everything runs locally. No external AI-detection API is used.

Built as a final-year diploma project (Computer Engineering).

## Features

- AI-generated vs. real classification with FAKE / REAL probabilities
- Grad-CAM heatmap showing which regions influenced the prediction
- Image info (format, resolution, aspect ratio, megapixels, colour mode)
- Image statistics from the pixel data: brightness, contrast, sharpness and noise estimates, average RGB
- RGB colour histogram and dominant colours
- EXIF extraction (camera, timestamps, GPS present or not)
- SHA-256 and MD5 of the uploaded file
- JPEG quantization info and Error Level Analysis (ELA) for JPEG files
- 6-page PDF report (ReportLab)
- History of past analyses (SQLite) with search and filter, plus a dashboard with totals and charts
- Model page with architecture, dataset and evaluation numbers
- Downloads: PDF report, Grad-CAM image, analysis JSON

## Tech stack

- **Frontend:** React 19, Vite, Tailwind CSS v4, react-router-dom, recharts, lucide-react
- **Backend:** Flask, PyTorch / torchvision, Pillow, NumPy, ReportLab, SQLite
- **Model training:** PyTorch on a local GPU (see `train_local.py`)

## Project structure

```
frontend/                React app
  src/pages/             Dashboard, Analyze, History, Reports, Model
  src/components/        analyze/, common/, layout/
  src/services/api.js    all calls to the backend
backend/
  app.py                 Flask routes
  config.py              paths, limits, model metrics
  services/
    model_service.py     loads the checkpoint, prediction + Grad-CAM
    analysis_service.py  runs the full analysis and saves the images
    image_analysis.py    image info, statistics, histogram
    metadata_service.py  EXIF
    forensic_service.py  JPEG info + ELA
    report_service.py    PDF report
    history_service.py   SQLite history and dashboard queries
  utils/                 hashing, upload validation
  model/
    best_model.pt        checkpoint used by the app (v5)
    best_model_v3.pt     older v3 checkpoint, kept for reference, not loaded
  tests/                 pytest suite
train_local.py           training script
TRAINING_LOG.md          notes on the model versions I tried
```

At runtime the backend also creates `backend/data/` (SQLite database and saved images) and `backend/reports/` (generated PDFs). Both are git-ignored.

## Model

| | |
|---|---|
| Architecture | ResNet18, ImageNet-pretrained. `layer3`, `layer4` and the final layer are fine-tuned, the rest is frozen |
| Task | Binary classification: FAKE (AI-generated) vs. REAL |
| Training data | 210,000 images (105,000 per class), merged from four Kaggle datasets (below) |
| Test data | 38,000 images (19,000 per class) |
| Training | 14 epochs, about 7h32m on an RTX 3050 Laptop GPU (6 GB) |
| Best validation accuracy | 96.35% (epoch 13, the saved checkpoint) |
| Final test accuracy | 96.26% (epoch 14 weights) |

Datasets:

- [CIFAKE](https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images): objects, animals, vehicles
- [Real vs AI generated faces](https://www.kaggle.com/datasets/philosopher0808/real-vs-ai-generated-faces-dataset): human faces
- [AI vs human generated](https://www.kaggle.com/datasets/alessandrasala79/ai-vs-human-generated-dataset): nature and scenes
- [AI-generated images vs real images](https://www.kaggle.com/datasets/tristanzhang32/ai-generated-images-vs-real-images): Stable Diffusion / MidJourney / DALL-E mix

Because CIFAKE images are only 32x32, the training script adds resolution jitter, JPEG compression and blur augmentation so the model does not learn "sharp image = FAKE". The sampling from the three extra datasets is capped on purpose; `TRAINING_LOG.md` explains why.

**Confusion matrix (test set)**

|              | Predicted FAKE | Predicted REAL |
|--------------|---------------:|---------------:|
| Actual FAKE  | 18,300         | 700            |
| Actual REAL  | 723            | 18,277         |

| Class | Precision | Recall | F1 |
|-------|-----------|--------|----|
| FAKE  | 0.96      | 0.96   | 0.96 |
| REAL  | 0.96      | 0.96   | 0.96 |

Note: the same 38,000-image split was used both for per-epoch validation (to pick the best checkpoint) and for the final report, so there is no separate untouched test set. The classification report and confusion matrix come from the epoch 14 weights, not the saved epoch 13 checkpoint. These numbers are stored in `backend/config.py` and shown as-is in the app and PDF, they are not recomputed at runtime.

### Retraining

`train_local.py` merges the four datasets into the CIFAKE folder structure, trains, and saves the best checkpoint to `checkpoints/best_model.pt`. To use a new checkpoint, copy it to `backend/model/best_model.pt` and update the numbers in `backend/config.py`.

1. Download the four datasets and extract them next to `train_local.py` (folder names are at the top of the script).
2. Install a CUDA build of PyTorch, plus `pip install pandas scikit-learn`.
3. `python train_local.py`

The script saves its full state after every epoch and resumes automatically if it is interrupted.

## Setup

### Backend

```bash
cd backend
python -m venv venv

# Windows PowerShell
.\venv\Scripts\Activate.ps1
# macOS / Linux
source venv/bin/activate

pip install -r requirements.txt
python app.py
```

Runs on `http://localhost:5000`. Check it with:

```bash
curl http://localhost:5000/api/health
```

`requirements.txt` installs the CPU build of PyTorch.

### Frontend

```bash
cd frontend
npm install
npm run dev
```

Runs on `http://localhost:5173`. If the backend is somewhere other than `localhost:5000`, copy `frontend/.env.example` to `frontend/.env` and set `VITE_API_URL`.

## API

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/health` | Status, class names, device |
| POST | `/api/predict` | Prediction + Grad-CAM only (the original endpoint) |
| POST | `/api/analyze` | Full analysis, saved to history |
| POST | `/api/report` | PDF report. Send either an `image` file or an `analysis_id` |
| GET | `/api/report/<analysis_id>` | Download (or regenerate) the PDF for a saved analysis |
| GET | `/api/history` | List analyses. Query params: `prediction` (FAKE/REAL), `search` (filename), `limit` |
| GET | `/api/history/<analysis_id>` | One saved analysis |
| DELETE | `/api/history/<analysis_id>` | Delete a saved analysis |
| GET | `/api/dashboard` | Totals, FAKE/REAL split, average probability, recent items, timeline |
| GET | `/api/model-info` | Model details and metrics |

`/api/predict` and `/api/analyze` take the image as the multipart field `image`, and an optional form field `normalize_domain=true` (see Known limitations). The confidence tier in the response is `HIGH_MODEL_CONFIDENCE` at 90% or above, `MODERATE_MODEL_CONFIDENCE` at 70% or above, otherwise `LOWER_MODEL_CONFIDENCE`.

Errors come back as `{"error": "..."}` with status 400 (bad request), 404 (not found), 413 (too large), 415 (unsupported type) or 500. Tracebacks are only printed in the server console.

## Database

One SQLite table in `backend/data/database.sqlite`:

```sql
CREATE TABLE history (
    id TEXT PRIMARY KEY,
    filename TEXT NOT NULL,
    created_at TEXT NOT NULL,
    prediction TEXT NOT NULL,
    fake_probability REAL NOT NULL,
    real_probability REAL NOT NULL,
    sha256 TEXT NOT NULL,
    width INTEGER,
    height INTEGER,
    file_size INTEGER,
    report_available INTEGER DEFAULT 0,
    analysis_json TEXT NOT NULL
);
```

Images are not stored in the database. The original and the Grad-CAM overlay are saved as PNGs in `backend/data/artifacts/<analysis_id>/`, so reports can be regenerated later.

## Upload validation

- Extensions: jpg, jpeg, png, webp
- Max size: 15 MB
- The file signature (magic bytes) is checked. The browser's MIME type is only a soft check
- The image is fully decoded before analysis, so corrupted files return a 400 instead of crashing
- Filenames are sanitised

## Tests

```bash
cd backend
pip install pytest pytest-cov
pytest
```

85 tests covering validation, hashing, image analysis, EXIF, ELA, model inference and Grad-CAM, the history database, and every API route (see `backend/tests/README.md`). They load the real checkpoint and use a temporary database, so they take a little while on CPU. For coverage: `pytest --cov=services --cov=utils`.

The frontend has no automated tests.

## Known limitations

- The model only knows the generators and image types in its training data. It can fail on images from other generators.
- In my own informal check with ChatGPT-generated images (a small sample), 5 of 5 faces were classified FAKE (91-97% confidence), but 2 of 2 landscapes were classified REAL (95%+). Nature images from newer generators are not handled well yet.
- The Analyze page has an experimental "resolution-normalized inference" checkbox (on by default). It shrinks the image to 32x32 before classifying. It was added early on, before the training augmentation fix, and its effect on the current model has not been measured separately.
- Sharpness and noise are simple heuristics (Laplacian variance, high-frequency residual), not calibrated quality scores.
- ELA and JPEG details are visual aids, not proof of manipulation. Missing EXIF is common for screenshots and re-saved images and says nothing about AI generation by itself.
- The backend uses the Flask development server. `gunicorn` is in `requirements.txt` for running it properly.

## Future work

- Batch upload
- User accounts
- Configurable confidence thresholds
- More forensic signals (PRNU, copy-move detection)
- A dataset covering nature images from modern generators
