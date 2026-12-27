"""Convert backend/model/best_model.pt to ONNX for the server.

Run this after retraining (needs torch, torchvision, onnx):
    python tools/export_onnx.py
"""
import json
import os

import torch
import torch.nn as nn
from torchvision import models

MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "backend", "model")


class WithFeatures(nn.Module):
    """ResNet18 that also returns the last convolutional feature maps."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        n = self.net
        x = n.maxpool(n.relu(n.bn1(n.conv1(x))))
        features = n.layer4(n.layer3(n.layer2(n.layer1(x))))
        logits = n.fc(torch.flatten(n.avgpool(features), 1))
        return logits, features


def main():
    ckpt = torch.load(os.path.join(MODEL_DIR, "best_model.pt"), map_location="cpu")
    net = models.resnet18(weights=None)
    net.fc = nn.Linear(net.fc.in_features, 2)
    net.load_state_dict(ckpt["model_state_dict"])
    net.eval()

    torch.onnx.export(
        WithFeatures(net).eval(),
        torch.zeros(1, 3, 224, 224),
        os.path.join(MODEL_DIR, "model.onnx"),
        input_names=["image"],
        output_names=["logits", "features"],
        dynamo=False,
    )
    # Grad-CAM for a single linear head needs only that layer's weights
    with open(os.path.join(MODEL_DIR, "model_meta.json"), "w") as f:
        json.dump({"classes": ckpt["classes"],
                   "fc_weights": net.fc.weight.detach().tolist()}, f)
    print("Wrote model.onnx and model_meta.json")


if __name__ == "__main__":
    main()
