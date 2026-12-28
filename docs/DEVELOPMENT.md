# Development

## Setup

Needs Python 3.12 or newer and Node 22.

```bash
cd backend
python -m venv venv
venv\Scripts\activate          # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt pytest
python app.py
```

In a second terminal:

```bash
cd frontend
npm ci
npm run dev
```

## Configuration

| Variable | Used by | Default |
|---|---|---|
| `VITE_API_URL` | frontend, at build time | `http://localhost:5000` |
| `ALLOWED_ORIGINS` | backend | `*` |
| `MAX_IMAGE_PIXELS` | backend | 25000000 |
| `MAX_STORED_ANALYSES` | backend | 0 (keep all) |
| `RATE_LIMIT_PER_MINUTE` | backend | 12 |

Hosting settings are in [DEPLOY.md](../DEPLOY.md).

## Tests

```bash
cd backend && pytest
cd frontend && npm test && npm run build
```

GitHub Actions runs these on every push. The frontend has one test, for browser history; the interface itself is untested.

## Retraining

1. Install `backend/requirements-train.txt` with a CUDA build of PyTorch, plus `pandas` and `scikit-learn`.
2. Download the four datasets listed in the [model card](MODEL_CARD.md) next to `train_local.py`.
3. The script copies images into the CIFAKE folder. Use a freshly extracted copy if you change the sources, otherwise old copies can leak between train and test.
4. Run `python train_local.py`. The best model is saved to `checkpoints_v6/`.
5. Back up `backend/model/best_model.pt`, replace it, and run `python tools/export_onnx.py`.
6. Compare old and new with `python tools/evaluate.py <folder>` on images neither has trained on.
7. Update `MODEL_INFO` and `DISCLAIMER` in `backend/config.py`, the model card and the training log.
