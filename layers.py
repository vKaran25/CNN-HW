"""
============================================================
  layers.py — Every CNN layer built from scratch
  Library used: NumPy ONLY (for matrix math, like a calculator)
============================================================

Each layer has two functions:
  forward()  — computes output given input
  backward() — computes gradients using chain rule (backprop)
"""

import numpy as np


# ══════════════════════════════════════════════════════════
#  LAYER 1: CONVOLUTION
# ══════════════════════════════════════════════════════════
"""
CONCEPT:
  A filter (kernel) is a small matrix (e.g. 3×3) of learnable weights.
  We slide it across the image, computing a dot product at each position.
  This produces a "feature map" — a map of where that pattern appears.

  Multiple filters → multiple feature maps → the model learns many features.

MATH (for one filter f, one position (i,j)):
  output[i, j] = sum(input[i:i+fH, j:j+fW] * filter) + bias

SHAPES:
  X     : (N, C, H, W)     — N images, C channels, Height, Width
  W     : (F, C, fH, fW)   — F filters, each of size C×fH×fW
  b     : (F,)
  out   : (N, F, H_out, W_out)
"""

def conv_forward(X, W, b, stride=1, pad=1):
    N, C, H, Wi = X.shape
    F, C, fH, fW = W.shape

    H_out = (H + 2*pad - fH) // stride + 1
    W_out = (Wi + 2*pad - fW) // stride + 1

    # Pad input with zeros around the border
    # This lets the filter reach edge pixels
    X_pad = np.pad(X, ((0,0),(0,0),(pad,pad),(pad,pad)), mode='constant')

    out = np.zeros((N, F, H_out, W_out))

    # Slide each filter over every position in the image
    for n in range(N):           # for each image in batch
        for f in range(F):       # for each filter
            for i in range(H_out):
                for j in range(W_out):
                    # Extract patch (same size as filter)
                    patch = X_pad[n, :, i*stride:i*stride+fH,
                                        j*stride:j*stride+fW]
                    # Dot product of patch and filter + bias
                    out[n, f, i, j] = np.sum(patch * W[f]) + b[f]

    # Cache: save inputs for backward pass
    cache = (X, W, b, stride, pad, X_pad)
    return out, cache


def conv_backward(dout, cache):
    """
    BACKPROPAGATION through convolution.

    Given: dout = gradient of loss w.r.t. conv output
    Compute:
      dX — gradient w.r.t. input  (to pass back to previous layer)
      dW — gradient w.r.t. filters (to update filter weights)
      db — gradient w.r.t. biases  (to update biases)

    KEY INSIGHT: The gradient of a convolution is also a convolution.
    dX is computed by convolving dout with the FLIPPED filter.
    dW is computed by convolving the input with dout.
    """
    X, W, b, stride, pad, X_pad = cache
    N, C, H, Wi = X.shape
    F, C, fH, fW = W.shape
    N, F, H_out, W_out = dout.shape

    dX_pad = np.zeros_like(X_pad)
    dW     = np.zeros_like(W)
    db     = np.zeros_like(b)

    # db: sum gradients across all positions and images
    db = np.sum(dout, axis=(0, 2, 3))

    for n in range(N):
        for f in range(F):
            for i in range(H_out):
                for j in range(W_out):
                    patch = X_pad[n, :, i*stride:i*stride+fH,
                                        j*stride:j*stride+fW]
                    # dW: gradient for weights = input patch * upstream gradient
                    dW[f] += patch * dout[n, f, i, j]
                    # dX_pad: propagate gradient back through the filter
                    dX_pad[n, :, i*stride:i*stride+fH,
                                 j*stride:j*stride+fW] += W[f] * dout[n, f, i, j]

    # Remove padding to get dX in original shape
    dX = dX_pad[:, :, pad:-pad, pad:-pad] if pad > 0 else dX_pad
    return dX, dW, db


# ══════════════════════════════════════════════════════════
#  LAYER 2: RELU ACTIVATION
# ══════════════════════════════════════════════════════════
"""
CONCEPT:
  ReLU(x) = max(0, x)

  WHY? Without non-linear activations, stacking layers is pointless —
  any chain of linear operations collapses into a single linear op.
  ReLU introduces non-linearity so the network can learn complex patterns.

  It also helps with the "vanishing gradient" problem (compared to sigmoid).

DERIVATIVE:
  dReLU/dx = 1 if x > 0, else 0
  (gradient flows through only where the original value was positive)
"""

def relu_forward(X):
    out = np.maximum(0, X)
    cache = X
    return out, cache

def relu_backward(dout, cache):
    X = cache
    # Gradient is passed through only where X was positive
    dX = dout * (X > 0)
    return dX


# ══════════════════════════════════════════════════════════
#  LAYER 3: MAX POOLING
# ══════════════════════════════════════════════════════════
"""
CONCEPT:
  Divide the feature map into non-overlapping windows (e.g., 2×2).
  Keep only the MAXIMUM value in each window.

  WHY?
  1. Reduces spatial size → fewer parameters → less computation
  2. Provides TRANSLATION INVARIANCE: if a feature shifts slightly,
     the max of the region still captures it

  Example (2×2 max pool):
    [1, 3]  → max = 3
    [2, 4]

BACKPROP:
  Gradient flows ONLY to the position that had the maximum value.
  All other positions get gradient = 0.
"""

def maxpool_forward(X, pool_size=2, stride=2):
    N, C, H, W = X.shape
    H_out = (H - pool_size) // stride + 1
    W_out = (W - pool_size) // stride + 1

    out  = np.zeros((N, C, H_out, W_out))
    mask = np.zeros_like(X)  # Track which position was the max

    for n in range(N):
        for c in range(C):
            for i in range(H_out):
                for j in range(W_out):
                    h_start = i * stride
                    w_start = j * stride
                    patch = X[n, c, h_start:h_start+pool_size,
                                     w_start:w_start+pool_size]
                    max_val = np.max(patch)
                    out[n, c, i, j] = max_val
                    # Mark the position of the maximum (for backward pass)
                    mask[n, c, h_start:h_start+pool_size,
                               w_start:w_start+pool_size] = (patch == max_val)

    cache = (X, mask, pool_size, stride)
    return out, cache


def maxpool_backward(dout, cache):
    X, mask, pool_size, stride = cache
    N, C, H_out, W_out = dout.shape
    dX = np.zeros_like(X)

    for n in range(N):
        for c in range(C):
            for i in range(H_out):
                for j in range(W_out):
                    h_start = i * stride
                    w_start = j * stride
                    # Route the gradient to wherever the max was
                    dX[n, c, h_start:h_start+pool_size,
                               w_start:w_start+pool_size] += \
                        mask[n, c, h_start:h_start+pool_size,
                                   w_start:w_start+pool_size] * dout[n, c, i, j]
    return dX


# ══════════════════════════════════════════════════════════
#  LAYER 4: FLATTEN
# ══════════════════════════════════════════════════════════
"""
CONCEPT:
  Convert 3D feature maps (C × H × W) into a 1D vector.
  This connects the convolutional feature extractor to the
  fully connected classification layers.

  Shape: (N, C, H, W) → (N, C*H*W)
"""

def flatten_forward(X):
    cache = X.shape
    return X.reshape(X.shape[0], -1), cache

def flatten_backward(dout, cache):
    return dout.reshape(cache)


# ══════════════════════════════════════════════════════════
#  LAYER 5: FULLY CONNECTED (Dense)
# ══════════════════════════════════════════════════════════
"""
CONCEPT:
  Every neuron connects to every input value.
  Standard neural network layer: out = X @ W + b

  WHERE: @ means matrix multiplication

  WHY after convolutions?
  Convolutions detect WHERE features are (spatially).
  FC layers learn WHICH COMBINATION of features means which class.

BACKPROP:
  dX = dout @ W.T       (gradient w.r.t. input)
  dW = X.T @ dout       (gradient w.r.t. weights)
  db = sum(dout)        (gradient w.r.t. biases)
"""

def fc_forward(X, W, b):
    out = X @ W + b
    cache = (X, W, b)
    return out, cache

def fc_backward(dout, cache):
    X, W, b = cache
    dX = dout @ W.T
    dW = X.T @ dout
    db = np.sum(dout, axis=0)
    return dX, dW, db


# ══════════════════════════════════════════════════════════
#  LAYER 6: SOFTMAX + CROSS-ENTROPY LOSS (combined)
# ══════════════════════════════════════════════════════════
"""
SOFTMAX:
  Converts raw scores (logits) to probabilities.
  softmax(x_i) = exp(x_i) / sum(exp(x_j))
  All outputs are in [0,1] and sum to 1.0.

  Trick: subtract max(x) before exp() to avoid numerical overflow.
  This doesn't change the result (it cancels out) but is numerically stable.

CROSS-ENTROPY LOSS:
  Measures how far our probability distribution is from the true one.
  L = -sum(y_true * log(y_pred))
  For one-hot labels this simplifies to: L = -log(prob of correct class)

  WHY? It heavily penalizes confident WRONG predictions.
  If true class probability → 1, loss → 0 (perfect).
  If true class probability → 0, loss → infinity (terrible).

BACKPROP (combined softmax + cross-entropy):
  The gradient simplifies beautifully:
  d(Loss)/d(logits) = (predicted_probs - true_one_hot) / N
"""

def softmax_crossentropy_forward(logits, y_true_onehot):
    N = logits.shape[0]

    # Numerically stable softmax
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp_vals = np.exp(shifted)
    probs = exp_vals / np.sum(exp_vals, axis=1, keepdims=True)

    # Cross-entropy loss
    # Clip to avoid log(0)
    log_probs = np.log(np.clip(probs, 1e-12, 1.0))
    loss = -np.sum(y_true_onehot * log_probs) / N

    cache = (probs, y_true_onehot, N)
    return loss, probs, cache


def softmax_crossentropy_backward(cache):
    probs, y_true_onehot, N = cache
    # This is the elegant combined gradient of softmax + cross-entropy
    dlogits = (probs - y_true_onehot) / N
    return dlogits


# ══════════════════════════════════════════════════════════
#  DROPOUT (Regularization)
# ══════════════════════════════════════════════════════════
"""
CONCEPT:
  During training: randomly set some neuron outputs to 0.
  During testing: use all neurons, but scale by (1-rate).

  WHY? Forces the network to learn redundant representations.
  No single neuron can be relied upon, so the model generalizes better.

  "Inverted dropout": scale outputs by 1/(1-rate) during training
  so we don't need to scale during inference.
"""

def dropout_forward(X, rate=0.5, training=True):
    if not training:
        return X, None
    # Bernoulli mask: each neuron kept with probability (1-rate)
    mask = (np.random.rand(*X.shape) > rate) / (1.0 - rate)
    return X * mask, mask

def dropout_backward(dout, mask):
    if mask is None:
        return dout
    return dout * mask
