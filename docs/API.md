# HTTP API

Base URL: your backend address (`http://localhost:5000` locally). Responses are JSON except PDF reports.

## Headers and limits

- `X-Client-ID`: any string up to 64 characters. History, report and dashboard data are limited to the ID that created them. Requests **without** it share one common bucket. This is not authentication.
- Every `POST` counts towards a limit of 12 per minute per visitor (`RATE_LIMIT_PER_MINUTE`).
- Uploads: multipart field `image`; JPG, PNG or WEBP; up to 15 MB and `MAX_IMAGE_PIXELS` (25 MP by default).

## Endpoints

| Method and path | Purpose |
|---|---|
| `GET /api/health` | `status`, `classes`, `device` |
| `POST /api/predict` | Verdict and heatmap only; nothing is stored |
| `POST /api/analyze` | Full analysis; stored on the server |
| `POST /api/robustness` | Stress test; nothing is stored |
| `POST /api/report` | PDF from form field `analysis_id`, or from a new `image` |
| `GET /api/report/<id>` | PDF for a stored analysis |
| `GET /api/history` | Query: `prediction`, `search`, `limit` (integer, default 200) |
| `GET /api/history/<id>` | One stored analysis |
| `DELETE /api/history/<id>` | Delete it and its files |
| `GET /api/dashboard` | Totals, recent items, daily counts |
| `GET /api/model-info` | Figures shown on the Model page |

## Examples

```bash
curl -F "image=@photo.jpg" http://localhost:5000/api/predict
```

The response has `prediction`, `confidence` (percent), `probabilities`, `heatmap` (base64 PNG) and `domain_normalized`.

```bash
curl -H "X-Client-ID: me" -F "image=@photo.jpg" http://localhost:5000/api/analyze
```

Returns `analysis_id`, `filename`, `timestamp`, `prediction`, `confidence`, `fake_probability`, `real_probability`, `model_confidence_tier`, `image`, `statistics`, `histogram`, `metadata`, `hash`, `jpeg_forensics`, `ela` (`null` unless JPEG), `gradcam` and `model`.

`/api/robustness` returns `original_fake_probability`, `verdict`, `stability` (percent) and `edits`, each with `name`, `fake_probability` and `same_verdict`.

The optional form field `normalize_domain=true` on `predict` and `analyze` is a leftover workaround for the first model. The web app no longer sends it.

## Errors

Errors look like `{"error": "message"}`.

| Code | Meaning |
|---|---|
| 400 | Missing, empty or corrupt file |
| 404 | No such analysis for this client ID, or its files are gone |
| 413 | File or resolution too large |
| 415 | Unsupported type, or contents do not match |
| 429 | Upload limit reached |
| 500 | Unexpected error. A non-numeric `limit` also lands here |
