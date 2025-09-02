import numpy as np
import matplotlib.pyplot as plt
import os

def LoadMnistImg(filename):
    """Loads MNIST images from the specified file."""
    with open(filename, 'rb') as f:
        magic_number = int.from_bytes(f.read(4), 'big')
        num_images = int.from_bytes(f.read(4), 'big')
        rows = int.from_bytes(f.read(4), 'big')
        cols = int.from_bytes(f.read(4), 'big')

        images = np.fromfile(f, dtype=np.uint8).reshape(num_images, rows, cols)
    return images

def LoadMnistData(train_images_file, test_images_file):
    """Loads MNIST images and returns them as a tuple (train_images, test_images)."""
    if not (os.path.exists(train_images_file) and os.path.exists(test_images_file)):
        raise FileNotFoundError("One or both image files not found. Check paths.")

    train_images = LoadMnistImg(train_images_file)
    test_images = LoadMnistImg(test_images_file)
    return train_images, test_images

# File paths
train_images_path = "/Users/kush/Documents/Machine Learning/Assignment 1/train-images.idx3-ubyte"
test_images_path = "/Users/kush/Documents/Machine Learning/Assignment 1/t10k-images.idx3-ubyte"

try:
    train_images, test_images = LoadMnistData(train_images_path, test_images_path)

    print(f"Loaded {train_images.shape[0]} training images and {test_images.shape[0]} test images.")

    # Display some training images
    fig, axes = plt.subplots(2, 5, figsize=(10, 5))
    for i, ax in enumerate(axes.flat):
        ax.imshow(train_images[i], cmap='gray')
        ax.set_title(f"Train {i}")
        ax.axis('off')
    plt.show()

    # Display some test images
    fig, axes = plt.subplots(2, 5, figsize=(10, 5))
    for i, ax in enumerate(axes.flat):
        ax.imshow(test_images[i], cmap='gray')
        ax.set_title(f"Test {i}")
        ax.axis('off')
    plt.show()

except FileNotFoundError as e:
    print(e)