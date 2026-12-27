"""Accuracy and ROC-AUC on your own images.

    python tools/evaluate.py my_test     (folders: my_test/real, my_test/fake)
Use pictures that were never part of training.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

import numpy as np
from PIL import Image

from services.model_service import fake_probability


def scores(folder):
    files = [f for f in folder.rglob("*") if f.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}]
    if not files:
        sys.exit(f"No images in {folder}")
    return np.array([fake_probability(Image.open(f)) for f in files])


root = Path(sys.argv[1])
real, fake = scores(root / "real"), scores(root / "fake")
tn, tp = int((real < 50).sum()), int((fake >= 50).sum())
diff = fake[:, None] - real[None, :]
print(f"real: {tn}/{len(real)} correct   fake: {tp}/{len(fake)} correct")
print(f"accuracy: {(tn + tp) / (len(real) + len(fake)):.3f}")
print(f"ROC-AUC:  {((diff > 0) + 0.5 * (diff == 0)).mean():.3f}")
