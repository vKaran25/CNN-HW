"""
============================================================
  predict.py — Classify a single image using trained model
  Libraries: numpy, PIL, matplotlib  (NO TensorFlow/Keras)
============================================================
Usage:
  python predict.py path/to/image.jpg
"""

import sys
import numpy as np
import matplotlib.pyplot as plt

from model import PrismaCNN
from dataloader import load_image, CLASS_NAMES


def predict_image(img_path, model_path="best_model.npz"):
    # ── Load model ────────────────────────────────────────
    model = PrismaCNN(num_classes=len(CLASS_NAMES))
    model.load(model_path)

    # ── Load & preprocess image ───────────────────────────
    img_arr = load_image(img_path)          # Shape: (3, 32, 32)
    X = img_arr[np.newaxis, ...]            # Add batch dim: (1, 3, 32, 32)

    # ── Predict ───────────────────────────────────────────
    pred_idx, probs = model.predict(X)
    probs = probs[0]                        # Shape: (num_classes,)

    predicted_class = CLASS_NAMES[pred_idx[0]]
    confidence      = probs[pred_idx[0]] * 100

    # ── Print results ─────────────────────────────────────
    print(f"\n🎯 Prediction Results")
    print(f"   Image      : {img_path}")
    print(f"   Category   : {predicted_class.upper()}")
    print(f"   Confidence : {confidence:.1f}%\n")
    print("   All class probabilities:")
    for i, (cls, p) in enumerate(zip(CLASS_NAMES, probs)):
        bar = "█" * int(p * 30)
        marker = " ← predicted" if i == pred_idx[0] else ""
        print(f"   {cls:<15} {p*100:5.1f}%  {bar}{marker}")

    # ── Visualize ─────────────────────────────────────────
    from PIL import Image as PILImage
    raw = PILImage.open(img_path).convert('RGB').resize((200, 200))
    raw_arr = np.array(raw)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 5))

    ax1.imshow(raw_arr)
    ax1.set_title(f"Predicted: {predicted_class}\nConfidence: {confidence:.1f}%",
                  fontsize=12, fontweight='bold')
    ax1.axis('off')

    colors = ['#4a90d9'] * len(CLASS_NAMES)
    colors[pred_idx[0]] = '#e05c3a'
    ax2.barh(CLASS_NAMES, probs * 100, color=colors)
    ax2.set_xlabel('Confidence (%)')
    ax2.set_title('Class Probabilities')
    ax2.set_xlim(0, 100)
    ax2.grid(axis='x', alpha=0.3)

    plt.tight_layout()
    plt.savefig('prediction_result.png', dpi=150)
    plt.show()
    print("\n📸 Saved as prediction_result.png")

    return predicted_class, confidence


# ══════════════════════════════════════════════════════════
#  EVALUATION — Confusion Matrix & Accuracy (pure NumPy)
# ══════════════════════════════════════════════════════════

def evaluate(model_path="best_model.npz", dataset_dir="dataset"):
    """Compute accuracy and confusion matrix on validation set."""
    from dataloader import load_dataset, to_onehot, get_batches

    model = PrismaCNN(num_classes=len(CLASS_NAMES))
    model.load(model_path)

    _, _, X_val, y_val = load_dataset(dataset_dir)

    all_preds, all_true = [], []

    for X_batch, y_batch in get_batches(X_val, y_val, batch_size=8):
        pred_idx, _ = model.predict(X_batch)
        all_preds.extend(pred_idx.tolist())
        all_true.extend(y_batch.tolist())

    all_preds = np.array(all_preds)
    all_true  = np.array(all_true)

    # ── Accuracy ──────────────────────────────────────────
    accuracy = np.mean(all_preds == all_true) * 100
    print(f"\n📊 Overall Validation Accuracy: {accuracy:.2f}%\n")

    # ── Confusion Matrix (built from scratch) ─────────────
    n = len(CLASS_NAMES)
    cm = np.zeros((n, n), dtype=int)
    for true, pred in zip(all_true, all_preds):
        cm[true, pred] += 1

    # Print confusion matrix as text table
    print("Confusion Matrix (rows=True, cols=Predicted):\n")
    header = f"{'':>15}" + "".join(f"{c[:8]:>10}" for c in CLASS_NAMES)
    print(header)
    print("-" * (15 + 10*n))
    for i, cls in enumerate(CLASS_NAMES):
        row = f"{cls:>15}" + "".join(f"{cm[i,j]:>10}" for j in range(n))
        print(row)

    # ── Per-class metrics ─────────────────────────────────
    print("\nPer-class Precision, Recall, F1:\n")
    print(f"{'Class':<15} {'Precision':>10} {'Recall':>10} {'F1':>10}")
    print("-" * 47)
    for i, cls in enumerate(CLASS_NAMES):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp     # Column sum - diagonal
        fn = cm[i, :].sum() - tp     # Row sum - diagonal

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall    = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1        = (2 * precision * recall / (precision + recall)
                     if (precision + recall) > 0 else 0)

        print(f"{cls:<15} {precision:>10.3f} {recall:>10.3f} {f1:>10.3f}")

    # ── Plot confusion matrix ─────────────────────────────
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, cmap='Blues')
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(CLASS_NAMES, rotation=45, ha='right')
    ax.set_yticklabels(CLASS_NAMES)
    ax.set_xlabel('Predicted Label')
    ax.set_ylabel('True Label')
    ax.set_title('Confusion Matrix')

    for i in range(n):
        for j in range(n):
            ax.text(j, i, str(cm[i, j]), ha='center', va='center',
                    color='white' if cm[i,j] > cm.max()/2 else 'black')

    plt.colorbar(im)
    plt.tight_layout()
    plt.savefig('confusion_matrix.png', dpi=150)
    plt.show()
    print("\n📊 Confusion matrix saved to confusion_matrix.png")


# ── Entry point ───────────────────────────────────────────
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage:")
        print("  Predict:  python predict.py path/to/image.jpg")
        print("  Evaluate: python predict.py --evaluate")
        sys.exit(1)

    if sys.argv[1] == "--evaluate":
        evaluate()
    else:
        predict_image(sys.argv[1])