"""
============================================================
  train.py — Training loop for PRISMA Fest CNN
  Libraries: numpy, matplotlib, os  (NO TensorFlow/Keras)
============================================================

HOW TRAINING WORKS (one epoch):
  For each mini-batch of images:
  1. FORWARD PASS  — images flow through the network → loss computed
  2. BACKWARD PASS — gradients computed via chain rule (backprop)
  3. UPDATE        — Adam optimizer adjusts weights to reduce loss
  Repeat for all batches → that's one epoch.
  Do this for many epochs until the model converges.
"""

import os
import numpy as np
import matplotlib.pyplot as plt

from model import PrismaCNN
from dataloader import load_dataset, to_onehot, get_batches, augment_batch

# ── Hyperparameters ───────────────────────────────────────
EPOCHS      = 30
BATCH_SIZE  = 16      # Small batch: pure NumPy is slow — keep this ≤ 16
LEARN_RATE  = 0.001
NUM_CLASSES = 4
DATASET_DIR = "dataset"

print("=" * 55)
print("  PRISMA Fest CNN — Training from Scratch")
print("=" * 55)
print(f"  Epochs      : {EPOCHS}")
print(f"  Batch size  : {BATCH_SIZE}")
print(f"  Learn rate  : {LEARN_RATE}")
print(f"  Num classes : {NUM_CLASSES}")
print("=" * 55 + "\n")

# ── Load data ─────────────────────────────────────────────
X_train, y_train, X_val, y_val = load_dataset(DATASET_DIR)
y_train_oh = to_onehot(y_train, NUM_CLASSES)
y_val_oh   = to_onehot(y_val,   NUM_CLASSES)

# ── Build model ───────────────────────────────────────────
model = PrismaCNN(num_classes=NUM_CLASSES)
print()

# ── Tracking metrics across epochs ────────────────────────
history = {
    'train_loss': [], 'train_acc': [],
    'val_loss':   [], 'val_acc':  []
}

best_val_acc  = 0.0
patience      = 7          # Stop if no improvement for 7 epochs
patience_cnt  = 0

print("🚀 Starting training...\n")

for epoch in range(1, EPOCHS + 1):

    # ════════════════════════════════
    #  TRAINING PHASE
    # ════════════════════════════════
    train_losses, train_correct = [], 0
    train_total = 0

    for X_batch, y_batch in get_batches(X_train, y_train, BATCH_SIZE):
        y_batch_oh = to_onehot(y_batch, NUM_CLASSES)

        # Data augmentation (only during training)
        X_batch = augment_batch(X_batch)

        # 1. Forward pass: compute predictions + loss
        probs, loss = model.forward(X_batch, y_batch_oh, training=True)

        # 2. Backward pass: compute gradients
        grads = model.backward()

        # 3. Update weights using Adam
        model.adam_update(grads, lr=LEARN_RATE)

        # Track metrics
        train_losses.append(loss)
        preds = np.argmax(probs, axis=1)
        train_correct += np.sum(preds == y_batch)
        train_total   += len(y_batch)

    train_loss = np.mean(train_losses)
    train_acc  = train_correct / train_total

    # ════════════════════════════════
    #  VALIDATION PHASE
    #  (No weight updates — just evaluate)
    # ════════════════════════════════
    val_losses, val_correct = [], 0
    val_total = 0

    for X_batch, y_batch in get_batches(X_val, y_val, BATCH_SIZE):
        y_batch_oh = to_onehot(y_batch, NUM_CLASSES)
        # training=False: dropout disabled
        probs, loss = model.forward(X_batch, y_batch_oh, training=False)
        val_losses.append(loss)
        preds = np.argmax(probs, axis=1)
        val_correct += np.sum(preds == y_batch)
        val_total   += len(y_batch)

    val_loss = np.mean(val_losses)
    val_acc  = val_correct / val_total

    # ── Log metrics ───────────────────────────────────────
    history['train_loss'].append(train_loss)
    history['train_acc'].append(train_acc)
    history['val_loss'].append(val_loss)
    history['val_acc'].append(val_acc)

    print(f"Epoch {epoch:>3}/{EPOCHS} | "
          f"Train Loss: {train_loss:.4f}  Acc: {train_acc*100:.1f}% | "
          f"Val Loss: {val_loss:.4f}  Acc: {val_acc*100:.1f}%", end="")

    # ── Save best model ───────────────────────────────────
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        model.save("best_model")
        print("  ← best", end="")
        patience_cnt = 0
    else:
        patience_cnt += 1

    print()  # newline

    # ── Early stopping ────────────────────────────────────
    if patience_cnt >= patience:
        print(f"\n⏹  Early stopping at epoch {epoch} "
              f"(no improvement for {patience} epochs)")
        break

print(f"\n✅ Training complete!")
print(f"   Best Validation Accuracy : {best_val_acc * 100:.2f}%")

# ── Save final model ──────────────────────────────────────
model.save("final_model")

# ── Plot training history ─────────────────────────────────
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

epochs_range = range(1, len(history['train_acc']) + 1)

ax1.plot(epochs_range, [a*100 for a in history['train_acc']],
         label='Train', color='steelblue', linewidth=2)
ax1.plot(epochs_range, [a*100 for a in history['val_acc']],
         label='Validation', color='coral', linewidth=2)
ax1.set_title('Accuracy per Epoch')
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Accuracy (%)')
ax1.legend()
ax1.grid(True, alpha=0.3)

ax2.plot(epochs_range, history['train_loss'],
         label='Train', color='steelblue', linewidth=2)
ax2.plot(epochs_range, history['val_loss'],
         label='Validation', color='coral', linewidth=2)
ax2.set_title('Loss per Epoch')
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Loss')
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.suptitle('PRISMA Fest CNN — Training History', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('training_history.png', dpi=150)
plt.show()
print("📈 Training history saved to training_history.png")
