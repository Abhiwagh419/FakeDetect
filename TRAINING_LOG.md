# Training log

Notes on how the model changed over the project: what I tried, why, and the results. The deployed model is **v5**.

| Version | Data | Epochs | Val / test acc. | Status |
|---|---|---|---|---|
| v1 | CIFAKE | 8 | 97.77% / 97.63% | replaced (resolution shortcut) |
| v3 | CIFAKE + faces | 12 | 97.62% / 97.62% | replaced |
| v4 | CIFAKE + faces + nature | 14 | 98.25% / 98.25% | tried, reverted |
| v5 | CIFAKE + faces + nature + SD/MidJourney/DALL-E mix | 14 | 96.35% / 96.26% | **deployed** |

(There is no v2 checkpoint. It was a code change that got folded into v3 before any training run.)

The accuracies are on each version's own test set, so they are not directly comparable. Later test sets are larger and more varied.

## v1: CIFAKE only

- Data: [CIFAKE](https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images). CIFAR-10 style objects, animals and vehicles. The fake images were generated with Stable Diffusion 1.4 at 32x32.
- 100,000 train (50,000 / 50,000), 20,000 test (10,000 / 10,000)
- ResNet18 (ImageNet weights), only `layer4` and the final layer trained, 8 epochs
- Best validation accuracy 97.77%, test accuracy 97.63%

**Problem:** normal phone photos were classified FAKE with 99%+ confidence. All CIFAKE images are 32x32 and were just upscaled to 224x224, so every training image, real or fake, was blurry. The model never saw a sharp image and learned "sharp = FAKE". I confirmed this by looking at what a training image looks like at 224px compared to a real photo.

As a quick workaround I added the `normalize_domain` option at inference time (shrink the input to 32x32 and back up before classifying). This hides the symptom but does not fix the training data.

## v3: augmentation + faces

Two changes:

1. **Augmentation against the sharpness shortcut**
   - `RandomResolutionJitter`: with 60% probability, downscale to 24-200px and back up
   - `RandomJPEGCompression`: re-encode at quality 35-95
   - light Gaussian blur and colour jitter
   - also unfroze `layer3` since the task got harder
2. **Faces dataset.** CIFAKE has no people at all, so portraits were undefined behaviour. Added [real-vs-ai-generated-faces](https://www.kaggle.com/datasets/philosopher0808/real-vs-ai-generated-faces-dataset) (FFHQ real faces vs. Stable Diffusion, thispersondoesnotexist, SFHQ and faceswap fakes). The fake sources are very different in size, so I allocated samples per source folder so small sources (e.g. the 1,031 Stable Diffusion images) are fully included instead of being drowned out by a random pooled sample.

Setup: 140,000 train (70,000 / 70,000), 26,000 test (13,000 / 13,000), 12 epochs on Google Colab (T4), about 3 hours.

Results: best validation accuracy 97.62%, test accuracy 97.62%.

| | Predicted FAKE | Predicted REAL |
|---|---:|---:|
| Actual FAKE | 12,711 | 289 |
| Actual REAL | 330 | 12,670 |

The real photo that broke v1 was now classified REAL at 100% without `normalize_domain`, and 5 more personal photos (night portrait, heavy colour grading, bokeh) were all REAL at 99%+.

## v4: nature / scenery (tried and reverted)

**Problem:** v3 handled faces well but misclassified nature and landscape images, since neither CIFAKE nor the faces dataset has any.

**Change:** added [AI vs Human Generated](https://www.kaggle.com/datasets/alessandrasala79/ai-vs-human-generated-dataset) (portraits, landscapes, objects, scenes). It uses a CSV for labels (1 = AI, 0 = human) rather than folders per class, so I wrote a separate merge function for it and tested it on mock data first. This time I used the whole dataset (36,000 train + 3,975 test per class).

Setup: 212,000 train (106,000 / 106,000), 33,950 test (16,975 / 16,975), 14 epochs on Colab (T4).

Results: best validation accuracy 98.25% (epoch 14), test accuracy 98.25%.

| | Predicted FAKE | Predicted REAL |
|---|---:|---:|
| Actual FAKE | 16,685 | 290 |
| Actual REAL | 304 | 16,671 |

**Why I reverted it:** the held-out numbers were better than v3, but on real-world images from ChatGPT's image generator, v4 classified both the AI faces and the AI nature images as REAL with 97%+ confidence every time. v3 got the same face image right (FAKE, high confidence).

My explanation: none of the training sets contain images from OpenAI's generator, and every generator leaves different traces, so a detector often fails on a generator it has not seen. v3 probably got that face right partly by luck, because it still had a leftover bias towards calling sharp, clean images FAKE. v4 did not have that bias, so it had nothing to fall back on for unfamiliar content.

I went back to v3 as the deployed model, since reliable face detection was the priority. This run took four separate Colab sessions (about 9+ hours) because of free-tier disconnects. After the first lost run (9 epochs, 4.5 hours) I added resume-from-checkpoint (model, optimizer, scheduler and epoch saved every epoch to Google Drive), and every later disconnect was recoverable. Auto-downloading the full resume file (128.8 MB with optimizer state) hung Colab's `files.download()`, so only the 44.8 MB weights file is downloaded, and only when a new best epoch is saved.

## v5: more generator coverage (local training, deployed)

**Problem:** with v3 back in place, ChatGPT-generated faces were still often classified REAL.

**Approach:** merge four datasets, but with moderate caps instead of using everything. The v3 to v4 comparison suggested that more data does not reliably improve real-world results and can skew a class towards one visual style.

Added [AI-Generated Images vs Real Images](https://www.kaggle.com/datasets/tristanzhang32/ai-generated-images-vs-real-images) because it contains DALL-E images (the closest match to ChatGPT's generator), plus MidJourney and Stable Diffusion. Filenames carry no generator label, so the three can't be separated. Its real images are all stock photography (Pexels, Unsplash, WikiArt), so I capped it at 15,000 / 3,000 per class instead of the 24,000 / 6,000 available.

| Dataset | Role | Train per class | Test per class |
|---|---|---:|---:|
| CIFAKE | objects, animals, vehicles | 50,000 | 10,000 |
| Faces | human faces | 20,000 | 3,000 |
| AI vs Human | nature / scenes (capped lower than v4) | 20,000 | 3,000 |
| AI images vs real images | SD / MidJourney / DALL-E mix | 15,000 | 3,000 |

That gives 210,000 train images (105,000 / 105,000) and 38,000 test images (19,000 / 19,000).

**Training setup:** moved from Colab to my own machine (RTX 3050 Laptop GPU, 6 GB) to avoid the session limits. Mixed precision (AMP) and batch size 32 to fit in 6 GB. 14 epochs, about 7h32m. Learning rate 1e-4, halved every 4 epochs. Resume-from-checkpoint kept as a safety net.

**Bug during training:** the first run crashed in epoch 1 with `OSError: image file is truncated`. Among the 248,000 images from four scraped datasets, 7 files were corrupt (0.003%). I wrapped the image loader so an unreadable file is replaced with a grey placeholder and its path is printed, and training then ran through.

| Epoch | Train acc. | Val acc. | Note |
|---:|---:|---:|---|
| 1 | 87.75% | 92.82% | |
| 2 | 91.40% | 93.73% | |
| 3 | 92.76% | 94.58% | |
| 4 | 93.61% | 94.53% | small dip |
| 5 | 95.26% | 95.37% | |
| 6 | 95.80% | 95.90% | |
| 7 | 96.20% | 95.99% | |
| 8 | 96.50% | 95.84% | dip, same epoch as the learning rate drop |
| 9 | 97.28% | 96.05% | |
| 10 | 97.57% | 96.17% | |
| 11 | 97.76% | 96.12% | |
| 12 | 97.87% | 96.18% | |
| 13 | 98.26% | **96.35%** | best, this is the saved `best_model.pt` |
| 14 | 98.37% | 96.26% | |

The classification report and confusion matrix below come from the script's final evaluation, which ran on the epoch 14 weights, not the saved epoch 13 checkpoint. The two are very close (96.35% vs 96.26%). Also, the script uses the same 38,000-image split for per-epoch validation and for this final evaluation, so "validation" and "test" here are the same data.

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| FAKE | 0.96 | 0.96 | 0.96 |
| REAL | 0.96 | 0.96 | 0.96 |

| | Predicted FAKE | Predicted REAL |
|---|---:|---:|
| Actual FAKE | 18,300 | 700 |
| Actual REAL | 723 | 18,277 |

v5 scores lower than v3 and v4 on its own test set, but that test set is larger (38,000 vs 26,000) and covers four kinds of content instead of two.

**Real-world check (small, informal):**
- 5 ChatGPT-generated faces: all 5 classified FAKE, 91.0% to 96.99% confidence. This fixes the problem that caused the v4 revert.
- 2 ChatGPT-generated nature / landscape images: both classified REAL at 95%+. Still unsolved. The nature dataset covers that content but not that generator, and the DALL-E/MidJourney/SD dataset covers the generators but is mostly not nature. A dataset with both would probably be needed.
- 1 real photo (a screen capture / camera file): REAL at 95.93%, so no obvious regression on ordinary images.

I adopted v5 as the deployed model.

## Corrections added later

- The "AI vs Human" set is a general Shutterstock photo set (about a third show people), not a nature collection.
- WikiArt, part of the fourth set's real images, is artwork rather than photography.
- The v5 real-world check was run while resolution-normalized inference was on by default in the page, and the setting was not recorded. That option has since been removed.

## Frontend

1. First redesign: dark theme to a light, plain theme.
2. Second redesign: dashboard style with an indigo accent, animated nav indicator, count-up numbers, staggered card animation, and corner brackets on the upload preview that flash green or red when the verdict comes back.
3. `normalize_domain` was on by default in the UI before the v3 fix. The checkbox has since been removed. The difference was never measured.
