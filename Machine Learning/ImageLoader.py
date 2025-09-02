import numpy as np

def load_mnist_images(filename):
    with open(filename, 'rb') as f:
        _ = int.from_bytes(f.read(4), 'big')  # Magic number
        num_images = int.from_bytes(f.read(4), 'big')
        rows = int.from_bytes(f.read(4), 'big')
        cols = int.from_bytes(f.read(4), 'big')

        images = np.fromfile(f, dtype=np.uint8).reshape(num_images, rows * cols)  # Flatten images
    return images


file_path = "/Users/kush/Documents/Machine Learning/Assignment 1/t10k-images.idx3-ubyte"  
# Load test images
X_test = load_mnist_images(file_path)


print(f"Test images loaded: {X_test.shape}")  