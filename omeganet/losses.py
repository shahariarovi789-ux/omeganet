import numpy as np

class Loss:
  def forward(self, y_pred, y_true):
    raise NotImplementedError

  def backward(self):
    raise NotImplementedError


class MeanSquaredError(Loss):
  """
  Mean Squared Error Loss: L = (1/N) * sum((Y_pred - Y_true)^2)
  """
  def __init__(self):
    self.y_pred = None
    self.y_true = None

  def forward(self, y_pred, y_true):
    self.y_pred = y_pred
    self.y_true = y_true
    return np.mean((y_pred - y_true) ** 2)

  def backward(self):
    # dL/dY_pred = (2/N) * (Y_pred - Y_true)
    return 2.0 * (self.y_pred - self.y_true) / self.y_pred.size


class CrossEntropyLoss(Loss):
  """
  Categorical Cross-Entropy Loss: L = -(1/N) * sum(Y_true * log(Y_pred))
  Expects y_pred to be a probability distribution (e.g. from Softmax)
  and y_true to be one-hot encoded targets.
  """
  def __init__(self):
    self.y_pred = None
    self.y_true = None

  def forward(self, y_pred, y_true):
    self.y_pred = y_pred
    self.y_true = y_true
    
    # Clip probabilities to avoid log(0) undefined behavior
    y_pred_clipped = np.clip(y_pred, 1e-15, 1.0 - 1e-15)
    return -np.sum(self.y_true * np.log(y_pred_clipped)) / y_pred_clipped.shape[0]

  def backward(self):
    # dL/dY_pred = -(1/N) * (Y_true / Y_pred)
    y_pred_clipped = np.clip(self.y_pred, 1e-15, 1.0 - 1e-15)
    return - (self.y_true / y_pred_clipped) / y_pred_clipped.shape[0]
