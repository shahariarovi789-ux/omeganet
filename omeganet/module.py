class Module:
  """
  Abstract Base Class for all neural network layers and modules.
  Tracks parameters, gradients, and forward/backward flow.
  """
  def __init__(self):
    self.params = []
    self.grads = []
    self.training = True

  def forward(self, x):
    raise NotImplementedError

  def backward(self, output_gradient):
    raise NotImplementedError

  def get_params(self):
    return self.params

  def get_grads(self):
    return self.grads

  def train(self):
    self.training = True

  def eval(self):
    self.training = False
