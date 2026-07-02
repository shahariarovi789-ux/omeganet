import os
import gzip
import urllib.request
import numpy as np

def generate_spiral_dataset(points_per_class=100, num_classes=3):
  """
  Generates a non-linear 2D classification dataset (three intertwined spirals).
  Excellent for visualizing neural network decision boundaries.
  """
  N = points_per_class
  D = 2 # dimensions
  K = num_classes # classes
  
  X = np.zeros((N * K, D))
  y = np.zeros(N * K, dtype='uint8')
  
  for j in range(K):
    ix = range(N * j, N * (j + 1))
    r = np.linspace(0.0, 1, N) # radius
    t = np.linspace(j * 4, (j + 1) * 4, N) + np.random.randn(N) * 0.2 # theta
    X[ix] = np.c_[r * np.sin(t), r * np.cos(t)]
    y[ix] = j
    
  return X, y

def to_one_hot(y, num_classes):
  """
  Converts class indices to one-hot vectors.
  """
  one_hot = np.zeros((y.size, num_classes))
  one_hot[np.arange(y.size), y] = 1.0
  return one_hot


# --- Optional MNIST Loader from Raw Binary Files ---

MNIST_URLS = {
  "train_img": "https://storage.googleapis.com/cvdf-datasets/mnist/train-images-idx3-ubyte.gz",
  "train_lbl": "https://storage.googleapis.com/cvdf-datasets/mnist/train-labels-idx1-ubyte.gz",
  "test_img": "https://storage.googleapis.com/cvdf-datasets/mnist/t10k-images-idx3-ubyte.gz",
  "test_lbl": "https://storage.googleapis.com/cvdf-datasets/mnist/t10k-labels-idx1-ubyte.gz"
}

def download_mnist(target_dir="data"):
  os.makedirs(target_dir, exist_ok=True)
  for name, url in MNIST_URLS.items():
    filename = url.split("/")[-1]
    filepath = os.path.join(target_dir, filename)
    if not os.path.exists(filepath):
      print(f"[Datasets] Downloading {filename} from Google Cloud Mirror...")
      urllib.request.urlretrieve(url, filepath)
  print("[Datasets] All MNIST binary files downloaded.")

def load_mnist_images(filepath):
  with gzip.open(filepath, 'rb') as f:
    # Read binary header (magic, count, rows, cols)
    header = np.frombuffer(f.read(16), dtype=np.uint8)
    magic = (int(header[0]) << 24) | (int(header[1]) << 16) | (int(header[2]) << 8) | int(header[3])
    count = (int(header[4]) << 24) | (int(header[5]) << 16) | (int(header[6]) << 8) | int(header[7])
    rows = (int(header[8]) << 24) | (int(header[9]) << 16) | (int(header[10]) << 8) | int(header[11])
    cols = (int(header[12]) << 24) | (int(header[13]) << 16) | (int(header[14]) << 8) | int(header[15])
    
    # Read remaining image pixels
    data = np.frombuffer(f.read(), dtype=np.uint8)
    # Reshape and normalize to [0, 1] range
    return data.reshape(count, rows * cols).astype(np.float32) / 255.0

def load_mnist_labels(filepath):
  with gzip.open(filepath, 'rb') as f:
    # Read binary header (magic, count)
    f.read(8)
    data = np.frombuffer(f.read(), dtype=np.uint8)
    return data

def get_mnist_dataset(data_dir="data"):
  """
  Downloads, parses, and returns the MNIST dataset (images, labels) for training.
  """
  try:
    download_mnist(data_dir)
    
    X_train = load_mnist_images(os.path.join(data_dir, "train-images-idx3-ubyte.gz"))
    y_train = load_mnist_labels(os.path.join(data_dir, "train-labels-idx1-ubyte.gz"))
    X_test = load_mnist_images(os.path.join(data_dir, "t10k-images-idx3-ubyte.gz"))
    y_test = load_mnist_labels(os.path.join(data_dir, "t10k-labels-idx1-ubyte.gz"))
    
    return X_train, y_train, X_test, y_test
  except Exception as e:
    print(f"[Datasets] Failed to download or parse MNIST: {e}")
    print("[Datasets] Falling back to synthetic digits for sandbox testing.")
    # Return synthetic digits for fallback testing (count: 1000 images, flat size: 784, 10 classes)
    X_train = np.random.rand(1000, 784)
    y_train = np.random.randint(0, 10, 1000)
    X_test = np.random.rand(200, 784)
    y_test = np.random.randint(0, 10, 200)
    return X_train, y_train, X_test, y_test
