import numpy as np
from omeganet.module import Module

class ReLU(Module):
  """
  Rectified Linear Unit Activation: f(x) = max(0, x)
  """
  def __init__(self):
    super().__init__()
    self.x = None

  def forward(self, x):
    self.x = x
    return np.maximum(0, x)

  def backward(self, output_gradient):
    # f'(x) = 1 if x > 0 else 0
    return output_gradient * (self.x > 0)


class Sigmoid(Module):
  """
  Sigmoid Activation: f(x) = 1 / (1 + e^-x)
  """
  def __init__(self):
    super().__init__()
    self.y = None

  def forward(self, x):
    # Clip inputs to avoid numeric overflow
    clipped = np.clip(x, -500, 500)
    self.y = 1.0 / (1.0 + np.exp(-clipped))
    return self.y

  def backward(self, output_gradient):
    # f'(x) = f(x) * (1 - f(x)) = y * (1 - y)
    return output_gradient * self.y * (1.0 - self.y)


class Softmax(Module):
  """
  Softmax Activation: Normalizes input vector into a probability distribution
  """
  def __init__(self):
    super().__init__()
    self.y = None

  def forward(self, x):
    # Numeric stability shift (subtract max to avoid exponent overflow)
    max_x = np.max(x, axis=-1, keepdims=True)
    exp_x = np.exp(x - max_x)
    self.y = exp_x / np.sum(exp_x, axis=-1, keepdims=True)
    return self.y

  def backward(self, output_gradient):
    """
    Vectorized Softmax Gradient calculation:
    dL/dXi = Yi * (dL/dYi - sum_j(dL/dYj * Yj))
    """
    sum_dot = np.sum(output_gradient * self.y, axis=-1, keepdims=True)
    return self.y * (output_gradient - sum_dot)
