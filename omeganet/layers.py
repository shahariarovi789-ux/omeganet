import numpy as np
from omeganet.module import Module

class Linear(Module):
  """
  Fully Connected (Dense) Layer: Y = X . W + B
  """
  def __init__(self, in_features, out_features):
    super().__init__()
    # He (Kaiming) Normal Initialization (ideal for ReLU activations)
    self.weights = np.random.randn(in_features, out_features) * np.sqrt(2.0 / in_features)
    self.biases = np.zeros((1, out_features))
    
    # Store parameter references
    self.params = [self.weights, self.biases]
    
    # Gradients placeholder
    self.dweights = np.zeros_like(self.weights)
    self.dbiases = np.zeros_like(self.biases)
    self.grads = [self.dweights, self.dbiases]
    
    self.x = None

  def forward(self, x):
    self.x = x
    return np.dot(x, self.weights) + self.biases

  def backward(self, output_gradient):
    # Gradients with respect to weights: dL/dW = X^T . dL/dY
    self.dweights = np.dot(self.x.T, output_gradient)
    # Gradients with respect to biases: dL/dB = sum_rows(dL/dY)
    self.dbiases = np.sum(output_gradient, axis=0, keepdims=True)
    
    # Update local references inside self.grads list
    self.grads[0] = self.dweights
    self.grads[1] = self.dbiases
    
    # Gradient with respect to input: dL/dX = dL/dY . W^T (passed back to previous layer)
    return np.dot(output_gradient, self.weights.T)


class Dropout(Module):
  """
  Inverted Dropout Regularization Layer
  """
  def __init__(self, drop_rate=0.5):
    super().__init__()
    self.drop_rate = drop_rate
    self.mask = None

  def forward(self, x):
    if self.training and self.drop_rate > 0:
      # Keep rate is 1 - drop_rate
      keep_rate = 1.0 - self.drop_rate
      # Generate binary mask, scaled by 1/keep_rate (inverted dropout)
      self.mask = (np.random.rand(*x.shape) < keep_rate) / keep_rate
      return x * self.mask
    return x

  def backward(self, output_gradient):
    if self.training and self.drop_rate > 0:
      return output_gradient * self.mask
    return output_gradient
