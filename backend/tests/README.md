# Backend tests

85 pytest tests covering upload validation, hashing, image analysis, EXIF, JPEG/ELA, model inference + Grad-CAM, the SQLite history layer and every Flask route (using Flask's test client).

The model tests load the real checkpoint (`backend/model/best_model.pt`). The database, saved images and PDF reports go to a temporary folder for each test, not into `backend/data/` or `backend/reports/`.

## Run

```bash
cd backend
pip install pytest pytest-cov
pytest
```

With coverage:

```bash
pytest --cov=services --cov=utils --cov-report=term-missing
```

The model-based tests (inference, Grad-CAM, full analysis, report routes) are the slow ones because they run ResNet18 on CPU. Expect the suite to take roughly 10-15 seconds.

## Files

| File | What it tests |
|---|---|
| `test_validation.py` | extension, MIME type, size and magic-byte checks, filename sanitising |
| `test_hashing.py` | SHA-256 / MD5, analysis ID format |
| `test_image_analysis.py` | image info, brightness / contrast / sharpness / noise, histogram |
| `test_metadata_service.py` | EXIF extraction, including a regression test for GPS tag names |
| `test_forensic_service.py` | JPEG quantization info, Error Level Analysis |
| `test_model_service.py` | prediction and Grad-CAM with the trained model |
| `test_analysis_service.py` | the full analysis pipeline |
| `test_history_service.py` | save / list / filter / delete, dashboard stats |
| `test_api.py` | all routes, including error cases |
