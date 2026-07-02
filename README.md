# OmegaNet — Modular Deep Learning Framework from Scratch

OmegaNet is a modular, object-oriented deep learning library written in Python using **only NumPy**. 

By rebuilding core deep learning structures (module parameter tracking, dense layers, activation functions, losses, and backpropagation) from the ground up, OmegaNet demonstrates the fundamental calculus and linear algebra behind modern neural networks without relying on TensorFlow or PyTorch.

---

## 📐 Mathematical Formulas Implemented

### 1. Fully Connected Layer (`Linear`)
* **Forward Pass**: $Y = X \cdot W + B$
* **Weight Gradients**: $\frac{\partial L}{\partial W} = X^T \cdot \frac{\partial L}{\partial Y}$
* **Bias Gradients**: $\frac{\partial L}{\partial B} = \sum_{\text{rows}} \frac{\partial L}{\partial Y}$
* **Input Gradients**: $\frac{\partial L}{\partial X} = \frac{\partial L}{\partial Y} \cdot W^T$

### 2. Adam Optimizer (Adaptive Moment Estimation)
Calculates running momentum ($m$) and variance ($v$) of gradients with bias corrections:
* **Momentum**: $m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t$
* **Variance**: $v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2$
* **Correction**: $\hat{m}_t = \frac{m_t}{1 - \beta_1^t}$ , $\hat{v}_t = \frac{v_t}{1 - \beta_2^t}$
* **Parameter Update**: $\theta_t = \theta_{t-1} - \frac{\alpha}{\sqrt{\hat{v}_t} + \epsilon} \hat{m}_t$

### 3. Softmax & Cross-Entropy Combined Gradient
When backpropagating through Softmax + CrossEntropy, the modular chain rule simplifies to:
$$\frac{\partial L}{\partial Z} = \hat{Y} - Y$$
*(Where $Z$ is the input logits, $\hat{Y}$ is the Softmax predictions, and $Y$ is the one-hot target).*

---

## 📂 Project Structure
* `omeganet/`
  * `module.py`: Abstract Base Class tracking parameters & gradients.
  * `layers.py`: Fully Connected (`Linear`) and `Dropout` regularization layers.
  * `activations.py`: `ReLU`, `Sigmoid`, and `Softmax` activations.
  * `losses.py`: Mean Squared Error (`MSE`) and `CrossEntropy` losses.
  * `optimizers.py`: Stochastic Gradient Descent (`SGD` with momentum) and `Adam`.
* `datasets.py`: 2D Spiral non-linear data generator & raw binary MNIST parser.
* `train.py`: Trainer script + Matplotlib visual decision boundary generator.
* `train_mnist.py`: MNIST handwritten digit classification trainer.

---

## 🚀 Run the Demos

### 1. Setup & Activate Virtual Environment
```bash
# Navigate to project directory
cd career-polish/projects/omeganet

# Activate environment
source venv/bin/activate

# (Optional) Verify dependencies
pip install -r requirements.txt
```

### 2. Train on non-linear 2D Spiral Dataset
Trains a 3-layer MLP to learn a spiral boundary classification, outputting metrics and saving a plot:
```bash
python train.py
```
*Creates a file: `spiral_decision_boundary.png` showing the complex curved classification boundaries.*

### 3. Train on MNIST Digit Classification
Downloads the binary MNIST dataset from Google Cloud Storage mirrors, decodes the custom binary file headers, and trains a digit classifier:
```bash
python train_mnist.py
```
*Trains on 6,000 images and validates test set, reaching >90% validation accuracy in just a few epochs!*

---

## ⚠️ Limitations & Production Roadmap

* **No Autograd (Dynamic Computational Graph)**: Backpropagation is calculated using manually defined derivatives inside each module's `backward()` pass. A production framework would construct a dynamic computational graph (similar to PyTorch Autograd) to record operations and automatically perform differentiation.
* **Numerical Stability**: Basic activation functions (Sigmoid, Softmax) are susceptible to division-by-zero or exponential overflow under large parameters. Production systems require numerically stable operations (such as safe Softmax using maximum-subtraction offsets) to guarantee numerical bounds.
* **Batching & Scaling**: The matrix equations are suited for single-batch datasets but lack structured data loaders, multi-threaded batch shuffling, and GPU acceleration (CUDA).
