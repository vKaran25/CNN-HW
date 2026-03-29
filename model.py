"""
============================================================
  model.py — CNN Model class built entirely from scratch
  Uses ONLY: numpy, layers.py (our own file)
============================================================
"""

import numpy as np
from layers import (
    conv_forward, conv_backward,
    relu_forward, relu_backward,
    maxpool_forward, maxpool_backward,
    flatten_forward, flatten_backward,
    fc_forward, fc_backward,
    softmax_crossentropy_forward, softmax_crossentropy_backward,
    dropout_forward, dropout_backward
)


class PrismaCNN:
    """
    CNN Architecture:
    -----------------
    Input:  (N, 3, 32, 32)   — 3-channel 32×32 RGB image

    Block 1: Conv(8 filters, 3×3) → ReLU → MaxPool(2×2)
             Output: (N, 8, 16, 16)

    Block 2: Conv(16 filters, 3×3) → ReLU → MaxPool(2×2)
             Output: (N, 16, 8, 8)

    Flatten: (N, 16×8×8) = (N, 1024)

    FC1:     (N, 1024) → (N, 128) → ReLU → Dropout
    FC2:     (N, 128)  → (N, num_classes) → Softmax

    WHY these sizes? Smaller than the 150×150 version because
    our pure NumPy convolution loops are slow — 32×32 keeps
    training feasible while demonstrating all concepts correctly.
    """

    def __init__(self, num_classes=5):
        self.num_classes = num_classes

        # ── Weight Initialization ──────────────────────────────
        # He initialization: scale = sqrt(2 / fan_in)
        # WHY? Random small weights prevent vanishing/exploding gradients.
        # Scaling by sqrt(2/fan_in) is optimal for ReLU activations.
        np.random.seed(42)

        # Conv1: 8 filters of shape (3, 3, 3) = (F, C_in, fH, fW)
        self.W1 = np.random.randn(8, 3, 3, 3)  * np.sqrt(2.0 / (3*3*3))
        self.b1 = np.zeros(8)

        # Conv2: 16 filters of shape (8, 3, 3)
        self.W2 = np.random.randn(16, 8, 3, 3) * np.sqrt(2.0 / (8*3*3))
        self.b2 = np.zeros(16)

        # FC1: 1024 → 128
        self.W3 = np.random.randn(1024, 128) * np.sqrt(2.0 / 1024)
        self.b3 = np.zeros(128)

        # FC2: 128 → num_classes
        self.W4 = np.random.randn(128, num_classes) * np.sqrt(2.0 / 128)
        self.b4 = np.zeros(num_classes)

        # ── Adam optimizer state for each parameter ───────────
        # Adam tracks two "moment" estimates for each weight.
        # m = first moment (mean of gradients)
        # v = second moment (variance of gradients)
        self._init_adam()

        print(f"✅ PrismaCNN initialized")
        print(f"   Conv1 weights : {self.W1.shape}")
        print(f"   Conv2 weights : {self.W2.shape}")
        print(f"   FC1 weights   : {self.W3.shape}")
        print(f"   FC2 weights   : {self.W4.shape}")

    def _init_adam(self):
        """Initialize Adam moment estimates as zeros for all weights."""
        self.t = 0  # timestep
        self.m = {k: np.zeros_like(v) for k, v in self._params().items()}
        self.v = {k: np.zeros_like(v) for k, v in self._params().items()}

    def _params(self):
        return {
            'W1': self.W1, 'b1': self.b1,
            'W2': self.W2, 'b2': self.b2,
            'W3': self.W3, 'b3': self.b3,
            'W4': self.W4, 'b4': self.b4,
        }

    # ──────────────────────────────────────────────────────────
    #  FORWARD PASS
    #  Each input image flows through all layers in sequence.
    #  We save "caches" at each step for use in backpropagation.
    # ──────────────────────────────────────────────────────────
    def forward(self, X, y_onehot=None, training=True):
        """
        X        : input images (N, 3, 32, 32)
        y_onehot : one-hot labels (N, num_classes), needed for loss
        training : True during training (enables dropout), False at test time
        """
        self.caches = {}

        # ── Block 1 ──────────────────────────────────────────
        out, self.caches['conv1'] = conv_forward(X,     self.W1, self.b1)
        out, self.caches['relu1'] = relu_forward(out)
        out, self.caches['pool1'] = maxpool_forward(out)

        # ── Block 2 ──────────────────────────────────────────
        out, self.caches['conv2'] = conv_forward(out,   self.W2, self.b2)
        out, self.caches['relu2'] = relu_forward(out)
        out, self.caches['pool2'] = maxpool_forward(out)

        # ── Flatten ───────────────────────────────────────────
        out, self.caches['flat']  = flatten_forward(out)

        # ── FC1 ───────────────────────────────────────────────
        out, self.caches['fc1']   = fc_forward(out, self.W3, self.b3)
        out, self.caches['relu3'] = relu_forward(out)
        out, self.caches['drop']  = dropout_forward(out, rate=0.5,
                                                     training=training)

        # ── FC2 (output layer) ────────────────────────────────
        out, self.caches['fc2']   = fc_forward(out, self.W4, self.b4)

        # ── Loss ──────────────────────────────────────────────
        if y_onehot is not None:
            loss, probs, self.caches['loss'] = \
                softmax_crossentropy_forward(out, y_onehot)
            return probs, loss
        else:
            # Inference: just return softmax probabilities
            shifted = out - np.max(out, axis=1, keepdims=True)
            probs = np.exp(shifted) / np.sum(np.exp(shifted),
                                             axis=1, keepdims=True)
            return probs, None

    # ──────────────────────────────────────────────────────────
    #  BACKWARD PASS (Backpropagation)
    #
    #  We go BACKWARD through the network, applying chain rule
    #  at each layer to compute how much each weight contributed
    #  to the error.
    #
    #  Chain rule: dL/dW = dL/d(out) * d(out)/dW
    #
    #  Each layer's backward() receives the gradient from the
    #  layer above and returns the gradient for the layer below.
    # ──────────────────────────────────────────────────────────
    def backward(self):
        grads = {}

        # Start: gradient from loss w.r.t. final layer output
        dout = softmax_crossentropy_backward(self.caches['loss'])

        # ── FC2 backward ──────────────────────────────────────
        dout, grads['dW4'], grads['db4'] = fc_backward(dout, self.caches['fc2'])

        # ── Dropout backward ──────────────────────────────────
        dout = dropout_backward(dout, self.caches['drop'][1] if
                                isinstance(self.caches['drop'], tuple)
                                else self.caches['drop'])

        # ── ReLU3 backward ────────────────────────────────────
        dout = relu_backward(dout, self.caches['relu3'])

        # ── FC1 backward ──────────────────────────────────────
        dout, grads['dW3'], grads['db3'] = fc_backward(dout, self.caches['fc1'])

        # ── Flatten backward ──────────────────────────────────
        dout = flatten_backward(dout, self.caches['flat'])

        # ── MaxPool2 backward ─────────────────────────────────
        dout = maxpool_backward(dout, self.caches['pool2'])

        # ── ReLU2 backward ────────────────────────────────────
        dout = relu_backward(dout, self.caches['relu2'])

        # ── Conv2 backward ────────────────────────────────────
        dout, grads['dW2'], grads['db2'] = conv_backward(dout, self.caches['conv2'])

        # ── MaxPool1 backward ─────────────────────────────────
        dout = maxpool_backward(dout, self.caches['pool1'])

        # ── ReLU1 backward ────────────────────────────────────
        dout = relu_backward(dout, self.caches['relu1'])

        # ── Conv1 backward ────────────────────────────────────
        _, grads['dW1'], grads['db1'] = conv_backward(dout, self.caches['conv1'])

        return grads

    # ──────────────────────────────────────────────────────────
    #  ADAM OPTIMIZER
    #
    #  Plain SGD: W = W - lr * dW  (simple but slow)
    #
    #  Adam is smarter: it adapts the learning rate per parameter.
    #  - m (momentum): running average of gradients
    #  - v (velocity): running average of SQUARED gradients
    #  - Bias-corrected: divides by (1-beta^t) to correct early steps
    #
    #  Update rule:
    #    m = beta1 * m + (1-beta1) * grad
    #    v = beta2 * v + (1-beta2) * grad^2
    #    m_hat = m / (1 - beta1^t)
    #    v_hat = v / (1 - beta2^t)
    #    W = W - lr * m_hat / (sqrt(v_hat) + epsilon)
    # ──────────────────────────────────────────────────────────
    def adam_update(self, grads, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8):
        self.t += 1  # Increment timestep

        param_grad_map = [
            ('W1', 'dW1'), ('b1', 'db1'),
            ('W2', 'dW2'), ('b2', 'db2'),
            ('W3', 'dW3'), ('b3', 'db3'),
            ('W4', 'dW4'), ('b4', 'db4'),
        ]

        for param_name, grad_name in param_grad_map:
            g = grads[grad_name]

            # Update biased first and second moment estimates
            self.m[param_name] = beta1 * self.m[param_name] + (1 - beta1) * g
            self.v[param_name] = beta2 * self.v[param_name] + (1 - beta2) * g**2

            # Bias-corrected estimates
            m_hat = self.m[param_name] / (1 - beta1**self.t)
            v_hat = self.v[param_name] / (1 - beta2**self.t)

            # Update parameter
            param = getattr(self, param_name)
            param -= lr * m_hat / (np.sqrt(v_hat) + eps)
            setattr(self, param_name, param)

    def predict(self, X):
        """Run forward pass without computing loss. Returns predicted class index."""
        probs, _ = self.forward(X, training=False)
        return np.argmax(probs, axis=1), probs

    def save(self, path):
        """Save all weights to a .npz file."""
        np.savez(path,
                 W1=self.W1, b1=self.b1,
                 W2=self.W2, b2=self.b2,
                 W3=self.W3, b3=self.b3,
                 W4=self.W4, b4=self.b4)
        print(f"💾 Model saved to {path}.npz")

    def load(self, path):
        """Load weights from a .npz file."""
        data = np.load(path)
        self.W1, self.b1 = data['W1'], data['b1']
        self.W2, self.b2 = data['W2'], data['b2']
        self.W3, self.b3 = data['W3'], data['b3']
        self.W4, self.b4 = data['W4'], data['b4']
        self._init_adam()
        print(f"📦 Model loaded from {path}")
