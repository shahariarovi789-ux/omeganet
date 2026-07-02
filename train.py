import os
import numpy as np
import matplotlib.pyplot as plt
from datasets import generate_spiral_dataset, to_one_hot
from omeganet import Linear, ReLU, Softmax, CrossEntropyLoss, Adam

# PyTorch-like Sequential container class
class Sequential:
  def __init__(self, layers):
    self.layers = layers

  def forward(self, x):
    out = x
    for layer in self.layers:
      out = layer.forward(out)
    return out

  def backward(self, loss_gradient):
    grad = loss_gradient
    for layer in reversed(self.layers):
      grad = layer.backward(grad)
    return grad

  def train(self):
    for layer in self.layers:
      layer.train()

  def eval(self):
    for layer in self.layers:
      layer.eval()

def plot_decision_boundary(model, X, y, filepath="decision_boundary.png"):
  """
  Plots the decision boundary of the neural network by evaluating a dense grid of 2D points.
  """
  h = 0.02
  x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
  y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
  xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))
  
  # Predict classes on grid
  grid_points = np.c_[xx.ravel(), yy.ravel()]
  model.eval()
  probs = model.forward(grid_points)
  predictions = np.argmax(probs, axis=1)
  predictions = predictions.reshape(xx.shape)
  
  plt.figure(figsize=(10, 8))
  # Plot contour regions
  plt.contourf(xx, yy, predictions, cmap=plt.cm.Spectral, alpha=0.8)
  # Scatter data points
  plt.scatter(X[:, 0], X[:, 1], c=y, s=40, edgecolors='k', cmap=plt.cm.Spectral)
  plt.xlim(xx.min(), xx.max())
  plt.ylim(yy.min(), yy.max())
  plt.title("OmegaNet Decision Boundary on 3-Class Spiral Dataset")
  plt.xlabel("Feature 1")
  plt.ylabel("Feature 2")
  plt.savefig(filepath, dpi=150)
  plt.close()
  print(f"[Train] Decision boundary plot saved to: {filepath}")

def main():
  print("[Train] Generating synthetic Spiral classification dataset...")
  X, y = generate_spiral_dataset(points_per_class=150, num_classes=3)
  y_one_hot = to_one_hot(y, num_classes=3)
  
  # Build a 3-layer Multi-Layer Perceptron (MLP)
  model = Sequential([
    Linear(2, 64),
    ReLU(),
    Linear(64, 32),
    ReLU(),
    Linear(32, 3),
    Softmax()
  ])
  
  loss_fn = CrossEntropyLoss()
  # Use Adam Optimizer
  optimizer = Adam(model.layers, lr=0.01)
  
  epochs = 200
  batch_size = 64
  num_samples = X.shape[0]
  
  print(f"[Train] Training model for {epochs} epochs with Adam optimizer...")
  
  for epoch in range(epochs):
    # Shuffle dataset each epoch
    indices = np.arange(num_samples)
    np.random.shuffle(indices)
    X_shuffled = X[indices]
    y_shuffled = y_one_hot[indices]
    
    epoch_loss = 0
    num_batches = int(np.ceil(num_samples / batch_size))
    
    model.train()
    
    for b in range(num_batches):
      start = b * batch_size
      end = min(start + batch_size, num_samples)
      
      xb = X_shuffled[start:end]
      yb = y_shuffled[start:end]
      
      # 1. Forward Pass
      y_pred = model.forward(xb)
      
      # 2. Compute Loss
      loss = loss_fn.forward(y_pred, yb)
      epoch_loss += loss
      
      # 3. Backward Pass
      loss_grad = loss_fn.backward()
      model.backward(loss_grad)
      
      # 4. Optimizer Step
      optimizer.step()
      
    # Log progress every 20 epochs
    if (epoch + 1) % 20 == 0 or epoch == 0:
      model.eval()
      val_preds = model.forward(X)
      val_classes = np.argmax(val_preds, axis=1)
      accuracy = np.mean(val_classes == y) * 100
      avg_loss = epoch_loss / num_batches
      print(f"Epoch {epoch+1:03d} | Avg Loss: {avg_loss:.4f} | Training Accuracy: {accuracy:.2f}%")
      
  # Evaluate final performance
  model.eval()
  final_preds = model.forward(X)
  final_classes = np.argmax(final_preds, axis=1)
  final_accuracy = np.mean(final_classes == y) * 100
  print(f"\n[Train] Final Training Completed! Accuracy: {final_accuracy:.2f}%")
  
  # Plot boundary
  plot_decision_boundary(model, X, y, filepath="spiral_decision_boundary.png")

if __name__ == "__main__":
  main()
