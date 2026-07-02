import os
import numpy as np
from datasets import get_mnist_dataset, to_one_hot
from train import Sequential
from omeganet import Linear, ReLU, Softmax, CrossEntropyLoss, Adam

def main():
  print("[MNIST] Loading dataset...")
  # Download and extract MNIST binary bytes (or fallback to dummy dataset if no internet)
  X_train, y_train, X_test, y_test = get_mnist_dataset()
  
  # For speed in raw NumPy, let's train on a subset (e.g. 6000 train images, 1000 test images)
  # This runs in ~5 seconds on CPU while still demonstrating high learning accuracy
  num_train_subset = 6000
  num_test_subset = 1000
  
  X_train_sub = X_train[:num_train_subset]
  y_train_sub = y_train[:num_train_subset]
  X_test_sub = X_test[:num_test_subset]
  y_test_sub = y_test[:num_test_subset]
  
  y_train_onehot = to_one_hot(y_train_sub, num_classes=10)
  y_test_onehot = to_one_hot(y_test_sub, num_classes=10)
  
  print(f"[MNIST] Training Subset Size: {X_train_sub.shape[0]} images (flat size: {X_train_sub.shape[1]})")
  print(f"[MNIST] Testing Subset Size: {X_test_sub.shape[0]} images")
  
  # Build PyTorch-style Sequential MLP: 784 -> 128 -> 10
  model = Sequential([
    Linear(784, 128),
    ReLU(),
    Linear(128, 10),
    Softmax()
  ])
  
  loss_fn = CrossEntropyLoss()
  optimizer = Adam(model.layers, lr=0.003)
  
  epochs = 8
  batch_size = 128
  num_samples = X_train_sub.shape[0]
  
  print(f"[MNIST] Training model for {epochs} epochs using modular Adam optimizer...")
  
  for epoch in range(epochs):
    # Shuffle indices
    indices = np.arange(num_samples)
    np.random.shuffle(indices)
    X_shuffled = X_train_sub[indices]
    y_shuffled = y_train_onehot[indices]
    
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
      
      # 4. Parameter Update
      optimizer.step()
      
    # Validate on test set each epoch
    model.eval()
    test_preds = model.forward(X_test_sub)
    test_classes = np.argmax(test_preds, axis=1)
    test_accuracy = np.mean(test_classes == y_test_sub) * 100
    avg_loss = epoch_loss / num_batches
    print(f"Epoch {epoch+1:02d} | Train Loss: {avg_loss:.4f} | Test Validation Accuracy: {test_accuracy:.2f}%")
    
  # Final Evaluation
  model.eval()
  test_preds = model.forward(X_test_sub)
  test_classes = np.argmax(test_preds, axis=1)
  final_test_accuracy = np.mean(test_classes == y_test_sub) * 100
  print(f"\n[MNIST] Training Complete! Final Digit Classification Accuracy: {final_test_accuracy:.2f}%")

if __name__ == "__main__":
  main()
