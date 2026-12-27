"""Benchmark the model on images it has never seen and write EVALUATION.md.

    python tools/evaluate.py my_test

    my_test/real/<category>/...   e.g. real/faces, real/landscapes
    my_test/fake/<category>/...   e.g. fake/chatgpt-faces, fake/gemini-landscapes
"""
import math
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

import numpy as np
from PIL import Image

from services.model_service import fake_probability

TYPES = {".jpg", ".jpeg", ".png", ".webp"}


def interval(correct, n):
    """95% Wilson interval, in percent. Small samples give wide ranges."""
    z, p = 1.96, correct / n
    mid = p + z * z / (2 * n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return f"{100 * (mid - half) / (1 + z * z / n):.0f}-{100 * (mid + half) / (1 + z * z / n):.0f}%"


def row(name, correct, n):
    return f"| {name} | {correct}/{n} | {100 * correct / n:.1f}% | {interval(correct, n)} |"


def main(folder):
    scores = {"real": [], "fake": []}
    groups = {}
    for label in scores:
        for f in sorted((folder / label).rglob("*")):
            if f.suffix.lower() not in TYPES:
                continue
            p = fake_probability(Image.open(f))
            correct = (p >= 50) == (label == "fake")
            scores[label].append(p)
            group = f.parent.relative_to(folder).as_posix()
            hit, n = groups.get(group, (0, 0))
            groups[group] = (hit + correct, n + 1)
        if not scores[label]:
            sys.exit(f"No images in {folder / label}")

    real, fake = np.array(scores["real"]), np.array(scores["fake"])
    tn, tp = int((real < 50).sum()), int((fake >= 50).sum())
    diff = fake[:, None] - real[None, :]
    auc = ((diff > 0) + 0.5 * (diff == 0)).mean()

    lines = [
        "# Evaluation on unseen images", "",
        f"Run on {date.today()} with {len(real)} real and {len(fake)} AI-generated images.", "",
        "| Group | Correct | Accuracy | 95% interval |", "|---|---|---|---|",
        row("**All**", tn + tp, len(real) + len(fake)),
        *[row(g, *v) for g, v in sorted(groups.items())], "",
        f"ROC-AUC: {auc:.3f}",
    ]
    text = "\n".join(lines) + "\n"
    (ROOT / "EVALUATION.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(Path(sys.argv[1]))
