import numpy as np

class Optimizer:
  def __init__(self, layers, lr=0.01):
    self.layers = layers
    self.lr = lr

  def step(self):
    raise NotImplementedError


class SGD(Optimizer):
  """
  Stochastic Gradient Descent with optional momentum.
  """
  def __init__(self, layers, lr=0.01, momentum=0.9):
    super().__init__(layers, lr)
    self.momentum = momentum
    self.velocities = []
    
    # Initialize velocities for all trainable parameters
    for layer in self.layers:
      for param in layer.get_params():
        self.velocities.append(np.zeros_like(param))

  def step(self):
    velocity_idx = 0
    for layer in self.layers:
      params = layer.get_params()
      grads = layer.get_grads()
      
      for i in range(len(params)):
        # v = momentum * v - lr * grad
        self.velocities[velocity_idx] = (
          self.momentum * self.velocities[velocity_idx] - self.lr * grads[i]
        )
        # param = param + v
        params[i] += self.velocities[velocity_idx]
        velocity_idx += 1


class Adam(Optimizer):
  """
  Adam (Adaptive Moment Estimation) Optimizer.
  Combines momentum (first moments) and RMSProp scaling (second moments).
  """
  def __init__(self, layers, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8):
    super().__init__(layers, lr)
    self.beta1 = beta1
    self.beta2 = beta2
    self.eps = eps
    self.t = 0
    
    # Running moments lists
    self.m = []
    self.v = []
    
    # Initialize moments to zeros for all parameters
    for layer in self.layers:
      for param in layer.get_params():
        self.m.append(np.zeros_like(param))
        self.v.append(np.zeros_like(param))

  def step(self):
    self.t += 1
    param_idx = 0
    
    for layer in self.layers:
      params = layer.get_params()
      grads = layer.get_grads()
      
      for i in range(len(params)):
        g = grads[i]
        
        # Update biased first moment estimate
        # m = beta1 * m + (1 - beta1) * g
        self.m[param_idx] = self.beta1 * self.m[param_idx] + (1.0 - self.beta1) * g
        
        # Update biased second raw moment estimate
        # v = beta2 * v + (1 - beta2) * g^2
        self.v[param_idx] = self.beta2 * self.v[param_idx] + (1.0 - self.beta2) * (g ** 2)
        
        # Compute bias-corrected first moment estimate
        m_hat = self.m[param_idx] / (1.0 - self.beta1 ** self.t)
        
        # Compute bias-corrected second raw moment estimate
        v_hat = self.v[param_idx] / (1.0 - self.beta2 ** self.t)
        
        # Update parameters: w = w - lr * m_hat / (sqrt(v_hat) + eps)
        params[i] -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
        
        param_idx += 1
