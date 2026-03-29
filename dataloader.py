"""
============================================================
  dataloader.py — Load and prepare images
  Libraries used: os, numpy, PIL (image reading only)
============================================================
"""

import os
import numpy as np
from PIL import Image   # PIL is only for READING image files — not ML


IMG_SIZE    = 32        # Resize all images to 32×32
CLASS_NAMES = sorted(["food_stalls", "robotics", "cultural", "crowd"]) 
# CLASS_NAMES = sorted(["crowd"]) #used for test purpose

def load_image(path, size=IMG_SIZE):
    """
    Load one image from disk.
    Steps:
      1. Open the file with PIL
      2. Convert to RGB (in case it's grayscale or RGBA)
      3. Resize to IMG_SIZE × IMG_SIZE
      4. Convert to NumPy array → shape (H, W, 3)
      5. Normalize pixels: [0, 255] → [0.0, 1.0]
      6. Transpose: (H, W, C) → (C, H, W) — our CNN expects channels first
    """
    img = Image.open(path).convert('RGB')
    img = img.resize((size, size))
    arr = np.array(img, dtype=np.float32) / 255.0   # Normalize
    arr = arr.transpose(2, 0, 1)                    # (H,W,C) → (C,H,W)
    return arr


def load_dataset(dataset_dir='dataset', val_split=0.2):
    """
    Load all images from the dataset folder structure.

    Expected structure:
        dataset/
        ├── food_stalls/  (class 0)
        ├── robotics/     (class 1)
        ├── cultural/     (class 2)
        ├── gaming/       (class 3)
        └── crowd/        (class 4)

    Returns:
        X_train, y_train, X_val, y_val  — numpy arrays
    """
    X_all, y_all = [], []

    print("📂 Loading dataset...\n")
    for class_idx, class_name in enumerate(CLASS_NAMES):
        folder = os.path.join(dataset_dir, class_name)
        if not os.path.exists(folder):
            print(f"   ⚠️  Missing folder: {folder} — skipping")
            continue

        files = [f for f in os.listdir(folder)
                 if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

        if len(files) == 0:
            print(f"   ❌ No images found in {folder}")
            continue

        loaded = 0
        for fname in files:
            try:
                img = load_image(os.path.join(folder, fname))
                X_all.append(img)
                y_all.append(class_idx)
                loaded += 1
            except Exception as e:
                print(f"   ⚠️  Skipped {fname}: {e}")

        print(f"   ✅ {class_name:<15}: {loaded} images loaded")

    if len(X_all) == 0:
        raise ValueError("No images loaded! Check your dataset folder.")

    X = np.array(X_all, dtype=np.float32)  # (N, 3, 32, 32)
    y = np.array(y_all, dtype=np.int32)     # (N,)

    # ── Shuffle ───────────────────────────────────────────
    # IMPORTANT: shuffle before splitting so classes are mixed
    idx = np.random.permutation(len(X))
    X, y = X[idx], y[idx]

    # ── Train/Val split ───────────────────────────────────
    split = int(len(X) * (1 - val_split))
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]

    print(f"\n✅ Dataset loaded: {len(X)} total images")
    print(f"   Train : {len(X_train)} images")
    print(f"   Val   : {len(X_val)} images")
    print(f"   Classes: {CLASS_NAMES}\n")

    return X_train, y_train, X_val, y_val


def to_onehot(y, num_classes):
    """
    Convert integer labels to one-hot encoding.

    Example (3 classes):
      y = [0, 2, 1]
      →  [[1,0,0],
          [0,0,1],
          [0,1,0]]

    WHY? Cross-entropy loss needs one-hot format.
    """
    N = len(y)
    onehot = np.zeros((N, num_classes), dtype=np.float32)
    onehot[np.arange(N), y] = 1.0
    return onehot


def get_batches(X, y, batch_size=16):
    """
    Split dataset into mini-batches.

    WHY mini-batches instead of full dataset?
    - Full dataset: too much memory, slow per update
    - Single image: noisy gradients, doesn't use parallelism
    - Mini-batch (16-64): best of both worlds

    Yields (X_batch, y_batch) tuples.
    """
    N = len(X)
    idx = np.random.permutation(N)   # Shuffle each epoch
    X, y = X[idx], y[idx]

    for start in range(0, N, batch_size):
        end = min(start + batch_size, N)
        yield X[start:end], y[start:end]


def augment_batch(X):
    """
    Simple data augmentation — doubles effective dataset size.
    Applied to training batches only, NOT validation.

    Techniques used:
    1. Random horizontal flip
    2. Random brightness shift
    """
    augmented = X.copy()
    N = len(X)

    for i in range(N):
        # 50% chance of horizontal flip
        if np.random.rand() > 0.5:
            augmented[i] = augmented[i, :, :, ::-1]   # Flip width dimension

        # Random brightness: add/subtract up to 10% brightness
        noise = np.random.uniform(-0.1, 0.1)
        augmented[i] = np.clip(augmented[i] + noise, 0.0, 1.0)

    return augmented
