# Architecture

```mermaid
flowchart LR
  B[Browser: React app on Vercel] -->|image + X-Client-ID| A[Flask API on Render]
  A --> M[ResNet18 on ONNX Runtime]
  A --> F[Forensic analysis]
  A --> P[PDF builder]
  A --> S[(SQLite, temporary)]
  B --> I[(IndexedDB history)]
```

## Parts

| Path | Responsibility |
|---|---|
| `frontend/src/pages` | Dashboard, Analyze, History, Reports, Model |
| `frontend/src/services/api.js` | All calls to the API |
| `frontend/src/services/localHistory.js` | History and dashboard figures kept in the browser |
| `backend/app.py` | Routes, upload checks, rate limit, ownership |
| `backend/services/model_service.py` | Preprocessing, prediction, heatmap |
| `backend/services/analysis_service.py` | Runs one full analysis and manages stored files |
| `backend/services/forensic_service.py` | JPEG details and error level analysis |
| `backend/services/image_analysis.py` | Brightness, contrast, sharpness, noise, histograms |
| `backend/services/metadata_service.py` | EXIF fields |
| `backend/services/robustness_service.py` | Stress test |
| `backend/services/report_service.py` | PDF report |
| `backend/services/history_service.py` | SQLite storage |

## One analysis, step by step

1. The API checks the upload rate, then extension, declared type, size (15 MB), file signature and pixel count, and decodes the image fully.
2. The model receives a 224 × 224 copy and returns probabilities and feature maps.
3. Statistics, histogram, EXIF, SHA-256 and MD5 are computed. JPEG files also get quantisation details and error level analysis (re-saved at quality 90).
4. A preview (longest side up to 1600 px) and the heatmap are saved for the report.
5. The result is returned as JSON and the browser stores it with the original file.

The forensic measurements are shown to the reader. They do not feed into the verdict.

## Stress test

The image is reduced to at most 1024 px and classified, then classified again after each of eight edits: JPEG at 70 and 30, half and quarter size, blur, added noise, 10% cropped from each edge, and mirroring. "Stability" is the share of edits that keep the same verdict. It says nothing about whether that verdict is right. Because of the 1024 px copy, its first score can differ slightly from the main result.

## Decisions and their costs

**ONNX Runtime instead of PyTorch on the server.** The free host has 512 MB. In a local Linux test the PyTorch server idled near 440 MB and peaked near 1.5 GB on a 16 MP image. After moving to ONNX Runtime, processing large images in strips and removing extra copies, the peak was about 345 MB. The saving comes from all three changes together. It has not been measured on Render itself. The cost: a second model format that must be exported after retraining.

The conversion was compared with PyTorch on 60 generated test images, each with and without the old resolution option (120 predictions). Confidence matched and heatmaps differed by at most 1 level in 255. These were synthetic patterns, not photographs.

**History in the browser.** The free server's disk is wiped on restart. IndexedDB keeps the latest 30 analyses at no cost, but they do not move between devices and are lost if site data is cleared. If the server no longer has a report, the browser sends the stored image again; the new report has a new ID and time.

**One heavy job at a time.** A lock serialises inference and report building so memory stays predictable. Under load, requests wait.

**ResNet18.** Small enough to run on a CPU. Larger detectors, including ones built on pretrained vision-language features (Ojha et al., 2023), may generalise better but were not tried.

## Limits of the design

There are no accounts, no permanent database, no job queue and no monitoring beyond the host's logs. The free backend sleeps when idle and has 0.1 CPU.
