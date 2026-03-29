# PRISMA Fest CNN 🎯
### Image Classification built completely from scratch using Pure NumPy
> No TensorFlow. No PyTorch. No scikit-learn. Every layer, every gradient, every weight update — coded manually.

---

## What this project does

This project builds a CNN (Convolutional Neural Network) from scratch to classify photos from a college fest called **PRISMA** into 5 categories:

| Class | Description |
|---|---|
| `crowd` | Crowd shots from the fest |
| `food_stalls` | Food stalls and street food |
| `robotics` | Robotics competitions and robot-building events |
| `cultural` | Dance performances and cultural stage events |
| `gaming` | Gaming setups, esports events, LAN parties |

---

## Libraries used

| Library | Purpose |
|---|---|
| `numpy` | All matrix math — convolution, dot products, gradients |
| `Pillow` | Only for reading image files from disk |
| `matplotlib` | Plotting accuracy and loss graphs |
| `opencv-python` | Reading videos to extract frames |

---

## Project structure

```
prisma_project/
├── layers.py           ← Every CNN layer from scratch
├── model.py            ← CNN class — forward, backward, Adam
├── dataloader.py       ← Load images, batch, augment
├── train.py            ← Training loop
├── predict.py          ← Predict + evaluate
├── extract_frames.py   ← Build dataset from videos
├── requirements.txt    ← All dependencies
└── dataset/
    ├── crowd/
    ├── food_stalls/
    ├── robotics/
    ├── cultural/
    └── gaming/
```

---

## CNN Architecture

```
Input: (Batch, 3, 32, 32)  —  32x32 RGB image

Conv2D 8 filters 3x3  →  ReLU  →  MaxPool 2x2    →  (Batch, 8, 16, 16)
Conv2D 16 filters 3x3 →  ReLU  →  MaxPool 2x2    →  (Batch, 16, 8, 8)
Flatten                                            →  (Batch, 1024)
Dense 128  →  ReLU  →  Dropout 50%
Dense 5    →  Softmax                              →  (Batch, 5)
```

**What's implemented from scratch:**
- Convolution forward + backward
- ReLU forward + backward
- Max Pooling forward + backward
- Flatten forward + backward
- Fully Connected layers
- Softmax + Cross-Entropy Loss
- Backpropagation (chain rule)
- Adam Optimizer
- He Weight Initialisation
- Dropout (inverted)
- Data Augmentation (flip + brightness)

---

## Setup

```bash
pip install -r requirements.txt
```

---

## Step 1 — Build your dataset from videos

Put your videos into class folders:

```
videos/
├── crowd/
├── food_stalls/
├── robotics/
├── cultural/
└── gaming/
```

Then extract frames from each:

```bash
python extract_frames.py videos/crowd/       dataset/crowd       --per-video 10
python extract_frames.py videos/food_stalls/ dataset/food_stalls --per-video 10
python extract_frames.py videos/robotics/    dataset/robotics    --per-video 10
python extract_frames.py videos/cultural/    dataset/cultural    --per-video 10
python extract_frames.py videos/gaming/      dataset/gaming      --per-video 10
```

> **Tip:** Add `--skip-blur` to automatically reject shaky or blurry frames

Check your dataset:

```bash
python extract_frames.py summary
```

You need **80+ images per class** before training.

---

## Step 2 — Train

```bash
python train.py
```

You will see:

```
Epoch  1/30 | Train Loss: 1.6021  Acc: 21.3% | Val Loss: 1.5890  Acc: 24.0%
Epoch  5/30 | Train Loss: 1.2340  Acc: 52.1% | Val Loss: 1.3100  Acc: 48.5%  <- best
...
Training complete! Best Validation Accuracy: 68.40%
```

Best model is saved automatically as `best_model.npz`. Training history graph is saved as `training_history.png`.

---

## Step 3 — Predict

**Single image:**
```bash
python predict.py path/to/image.jpg
```

Output:
```
Prediction Results
   Category   : CROWD
   Confidence : 87.3%

   crowd           87.3%  ██████████████████████████
   food_stalls      5.2%  █
   gaming           4.1%  █
   cultural         2.1%
   robotics         1.3%
```

**Full evaluation (confusion matrix + F1 score):**
```bash
python predict.py --evaluate
```

---

## Results

| Metric | Value |
|---|---|
| Input size | 32 × 32 RGB |
| Classes | 5 |
| Optimizer | Adam (lr=0.001) |
| Batch size | 16 |
| Max epochs | 30 |
| Early stopping | 7 epochs patience |

---

## Key concepts

| Concept | Where | What it does |
|---|---|---|
| Convolution | `layers.py` | Detects local features — edges, shapes |
| ReLU | `layers.py` | Non-linearity, prevents vanishing gradients |
| Max Pooling | `layers.py` | Spatial downsampling, translation invariance |
| Backpropagation | `model.py` | Chain rule, computes all weight gradients |
| Adam Optimizer | `model.py` | Adaptive learning rate, faster convergence |
| Dropout | `layers.py` | Regularisation, prevents overfitting |
| Cross-Entropy | `layers.py` | Multi-class loss function |
| He Init | `model.py` | Optimal starting weights for ReLU networks |

---

*All code is original. No high-level ML library used.*