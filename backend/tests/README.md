# Backend tests

93 pytest tests covering upload validation, hashing, image statistics, EXIF, JPEG and error level analysis, inference and heatmaps, the database, the API routes, per-client history, the rate limit, the stress test and report text escaping.

Model tests load the ONNX model in `backend/model/`. Run `pytest` from `backend`.
