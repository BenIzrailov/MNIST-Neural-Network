# MNIST Neural Network

## Overview
This project demonstrates the fundamentals of building, training, and evaluating a neural network using PyTorch.  
The goal was to understand how forward propagation, backpropagation, and optimization work together to improve model accuracy through training.

The model was trained on the MNIST dataset, which contains 70,000 images of handwritten digits (0–9). By training over several epochs, I observed how adjusting weights and biases through gradient descent improves prediction performance.

---

## Project Objectives
- Understand the structure of a simple feedforward neural network (Multi-Layer Perceptron).
- Learn how forward and backward propagation work in PyTorch.
- Use the built-in MNIST dataset to train and test a classification model.
- Track loss and accuracy across multiple epochs to measure learning progress.

---

## Implementation Details
- **Framework:** PyTorch  
- **Dataset:** MNIST (loaded via `torchvision.datasets`)  
- **Architecture:**
  - Flatten layer: converts 28×28 images into 784-length vectors
  - Hidden Layer 1: 128 neurons with ReLU activation
  - Hidden Layer 2: 64 neurons with ReLU activation
  - Output Layer: 10 neurons (for digits 0–9)
- **Loss Function:** CrossEntropyLoss  
- **Optimizer:** Adam  
- **Batch Size:** 64  
- **Epochs:** 5  

Each epoch demonstrated a consistent decrease in training loss and increase in test accuracy, confirming effective learning.

---

## Results
After 5 epochs of training on a subset of the MNIST dataset:

| Epoch | Training Loss | Test Accuracy |
|--------|----------------|----------------|
| 1 | 0.8194 | 89.85% |
| 2 | 0.3074 | 91.41% |
| 3 | 0.2402 | 92.14% |
| 4 | 0.1957 | 92.95% |
| 5 | 0.1617 | 93.42% |

The steady improvement illustrates how backpropagation optimizes the network over time.

---

## Key Learnings
- Neural networks learn by adjusting weights and biases to minimize loss.
- Backpropagation is the process that drives this optimization through gradient descent.
- PyTorch automates much of this process but allows for clear insight into how each step works.
- Properly structured training loops (forward pass, loss calculation, backward pass, optimizer step) are the foundation of model development.

---

## Next Steps
- Experiment with **Convolutional Neural Networks (CNNs)** for image recognition tasks.
- Implement **visualizations** for training loss and accuracy curves.
- Explore **regularization** and **dropout** to prevent overfitting.
- Test on **Fashion-MNIST** or **CIFAR-10** for more complex image data.

---

## Author
**Ben Izrailov**  
[GitHub: BenIzrailov](https://github.com/BenIzrailov)

