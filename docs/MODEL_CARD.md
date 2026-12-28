# Model card: FakeDetect v5

What the deployed model is, what it was trained on, how well it has been measured and where it fails.

## Summary

| Item | Detail |
|---|---|
| Task | Label an image REAL (photographed or human-made) or FAKE (AI-generated or face-swapped) |
| Architecture | ResNet18 (He et al., 2016), ImageNet weights, final layer replaced with two outputs |
| Trained layers | `layer3`, `layer4`, `fc`. Earlier layers are frozen |
| Input | RGB, resized to 224 × 224 (aspect ratio not preserved), ImageNet normalisation |
| Output | Softmax probabilities for FAKE and REAL |
| Serving format | ONNX (`backend/model/model.onnx`), converted from `best_model.pt` |

## Intended use

A study project and a first-pass aid: it tells a person that an image deserves a closer look.

It should not be used as evidence in a dispute, for moderation decisions, to accuse anyone of faking a picture, or for any decision that affects a person. A REAL verdict does not show that an image is authentic.

## Training data

| Source | What it contains | Train per class | Test per class |
|---|---|---:|---:|
| [CIFAKE](https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images) | 32 × 32 images; fakes from Stable Diffusion 1.4 | 50,000 | 10,000 |
| [Real vs AI-generated faces](https://www.kaggle.com/datasets/philosopher0808/real-vs-ai-generated-faces-dataset) | Real faces from FFHQ; fakes from Stable Diffusion, thispersondoesnotexist, SFHQ and face swaps | 20,000 | 3,000 |
| [AI vs human-generated](https://www.kaggle.com/datasets/alessandrasala79/ai-vs-human-generated-dataset) | Shutterstock photos paired with generated versions; about a third show people | 20,000 | 3,000 |
| [AI-generated vs real images](https://www.kaggle.com/datasets/tristanzhang32/ai-generated-images-vs-real-images) | Stable Diffusion, MidJourney and DALL-E fakes; real images from Pexels, Unsplash and WikiArt | 15,000 | 3,000 |
| **Total** | | **105,000** | **19,000** |

Notes on the data:

- Earlier project notes call the third source the "nature/scenes" set. It does include scenery, but it is a general stock-photo set, not a landscape collection.
- WikiArt is artwork, so part of the REAL class in the fourth source is human-made art rather than photographs.
- Nearly half of the training images come from CIFAKE, which is only 32 × 32.
- The datasets carry their own licences and terms. Check each dataset page before reusing data.

## Training procedure

Adam, learning rate 0.0001, halved every 4 epochs; cross-entropy loss; batch size 32; mixed precision; 14 epochs on an RTX 3050 Laptop GPU (6 GB), about 7 h 32 min.

Augmentation: resolution jitter (60% of images, down to 24–200 px and back), JPEG re-compression (40%, quality 35–95), Gaussian blur (25%), horizontal flip, rotation up to 10°, and mild colour jitter. The resolution jitter exists because the first model learned that sharp images were fake.

## Measured performance

| Measure | Value |
|---|---|
| Accuracy of the saved model (epoch 13) on the 38,000-image split | 96.35% |
| Accuracy at the last epoch (14) | 96.26% |

The confusion matrix and class scores shown in the app belong to epoch 14, not to the deployed epoch 13 weights:

| | Predicted FAKE | Predicted REAL |
|---|---:|---:|
| Actual FAKE | 18,300 | 700 |
| Actual REAL | 723 | 18,277 |

**Read these figures as optimistic.** The same 38,000 images were used to choose the best epoch and to report accuracy, so there is no untouched test set for v5. They also come from the same sources as the training data. `train_local.py` now holds out a separate validation split, but v5 was trained before that change.

## Informal real-world check

| Input | Result |
|---|---|
| 5 ChatGPT-generated faces | 5 called FAKE (91.0–97.0%) |
| 2 ChatGPT-generated landscapes | 0 called FAKE; both REAL above 95% |
| 1 real camera file | REAL (95.9%) |

This is far too small to give a rate. It was also run while the web page had a "resolution-normalized inference" option switched on by default, and the setting used was not recorded. The option has since been removed, so these cases should be repeated.

No independent benchmark is committed yet. `tools/evaluate.py` creates one as `EVALUATION.md`.

## Known failure modes

- Generators that are absent from training. An earlier version (v4) scored 98.25% on its own test set and called every ChatGPT sample tried on it real.
- Edits such as heavy compression, resizing or cropping can change a verdict. The stress test in the app shows this for a given image.
- Softmax confidence is not calibrated. Wrong answers can exceed 95%.
- The image is squashed to 224 × 224, so fine detail in large pictures is lost.
- Performance across age, gender or skin tone has not been measured.

## The heatmap

The heatmap is a class activation map over the last 7 × 7 feature maps (Zhou et al., 2016). Because the network ends in average pooling and one linear layer, it matches Grad-CAM (Selvaraju et al., 2017). It shows which regions pushed the score, not which pixels were generated or edited.

## Version history

See [TRAINING_LOG.md](../TRAINING_LOG.md).

## References

- He, Zhang, Ren, Sun. [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385), 2016.
- Zhou et al. [Learning Deep Features for Discriminative Localization](https://arxiv.org/abs/1512.04150), 2016.
- Selvaraju et al. [Grad-CAM](https://arxiv.org/abs/1610.02391), 2017.
- Wang et al. [CNN-generated images are surprisingly easy to spot... for now](https://arxiv.org/abs/1912.11035), 2020.
- Ojha, Li, Lee. [Towards Universal Fake Image Detectors that Generalize Across Generative Models](https://arxiv.org/abs/2302.10174), 2023.
