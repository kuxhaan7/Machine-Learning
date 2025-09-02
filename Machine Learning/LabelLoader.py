import numpy as np

def load_mnist_labels(filename):
    with open(filename, 'rb') as f:
        _ = int.from_bytes(f.read(4), 'big')  # Magic number
        num_labels = int.from_bytes(f.read(4), 'big')

        labels = np.fromfile(f, dtype=np.uint8)
    return labels

file_path = "/Users/kush/Documents/Machine Learning/Assignment 1/t10k-labels.idx1-ubyte"

y_test = load_mnist_labels(file_path)
print(f"Test labels loaded: {y_test.shape}")  # Shape should be (10000,)
