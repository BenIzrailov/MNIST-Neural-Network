# ------------------------------
# Imports
# ------------------------------
import torch                       # Core PyTorch library: tensors, computation graph, etc.
import torch.nn as nn              # Neural network components (layers, loss functions)
from torch.utils.data import DataLoader, Subset  # Tools for batching and subset sampling
from torchvision import datasets, transforms     # Pre-built datasets and image transforms

# ------------------------------
# Configuration
# ------------------------------
DATASET = "MNIST"          # or "FashionMNIST" — choose dataset
BATCH_SIZE = 64            # Number of samples per batch (controls memory use and update frequency)
EPOCHS = 5                 # Number of full passes over the training data
LR = 1e-3                  # Learning rate — how aggressively the model updates weights
USE_SUBSET = True          # If True, only use a small portion of the dataset (faster)
SUBSET_SIZE = 10000        # How many samples to use when USE_SUBSET is True
SEED = 0                   # Random seed for reproducibility
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"  # Run on GPU if available, else CPU
torch.manual_seed(SEED)    # Ensures random operations (like data shuffling) are consistent

# ------------------------------
# Data loading and preprocessing
# ------------------------------
# Convert images (PIL format) into normalized tensors that PyTorch can process
transform = transforms.ToTensor()

# Download and prepare the training and testing datasets
if DATASET.lower() == "mnist":
    train_ds = datasets.MNIST(root="./data", train=True, transform=transform, download=True)
    test_ds  = datasets.MNIST(root="./data", train=False, transform=transform, download=True)
else:
    train_ds = datasets.FashionMNIST(root="./data", train=True, transform=transform, download=True)
    test_ds  = datasets.FashionMNIST(root="./data", train=False, transform=transform, download=True)

# Use only a subset of data if we’re experimenting and want fast runs
if USE_SUBSET:
    train_ds = Subset(train_ds, range(SUBSET_SIZE))

# DataLoader breaks the dataset into batches for training
# shuffle=True randomizes batches each epoch, improving generalization
train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
test_loader  = DataLoader(test_ds,  batch_size=512, shuffle=False)

# ------------------------------
# Model definition
# ------------------------------
# Define a simple feed-forward neural network (Multi-Layer Perceptron)
class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        # Sequential defines a stack of layers executed in order
        self.net = nn.Sequential(
            nn.Flatten(),            # Flatten 28x28 images into 784-length vectors
            nn.Linear(28*28, 128),   # Fully connected layer: 784 -> 128
            nn.ReLU(),               # ReLU activation adds non-linearity (important for deep learning)
            nn.Linear(128, 64),      # Hidden layer: 128 -> 64
            nn.ReLU(),               # Another non-linear transformation
            nn.Linear(64, 10),       # Output layer: 64 -> 10 (digits 0–9)
        )

    def forward(self, x):
        # Defines the forward pass (how data flows through the layers)
        return self.net(x)

# Instantiate the model and send it to CPU or GPU
model = MLP().to(DEVICE)

# ------------------------------
# Loss function and optimizer
# ------------------------------
# CrossEntropyLoss = suitable for classification tasks with multiple classes
criterion = nn.CrossEntropyLoss()

# Adam optimizer automatically adjusts learning rate for each parameter
optimizer = torch.optim.Adam(model.parameters(), lr=LR)

# ------------------------------
# Training loop (1 epoch)
# ------------------------------
def train_epoch(epoch):
    model.train()                      # Sets model to training mode (important for dropout/batchnorm)
    running_loss = 0.0                 # To accumulate total loss across batches

    # Iterate through each batch of data
    for x, y in train_loader:
        x, y = x.to(DEVICE), y.to(DEVICE)  # Move data to GPU if available

        optimizer.zero_grad()              # Clear gradients from previous batch
        logits = model(x)                  # Forward pass → raw predictions (logits)
        loss = criterion(logits, y)        # Compute loss (how wrong were we?)
        loss.backward()                    # Backpropagation → compute gradients
        optimizer.step()                   # Update model weights using the optimizer

        running_loss += loss.item() * x.size(0)  # Accumulate weighted loss

    # Compute average loss for the epoch
    epoch_loss = running_loss / len(train_loader.dataset)
    print(f"Epoch {epoch}: train loss = {epoch_loss:.4f}")

# ------------------------------
# Evaluation loop
# ------------------------------
def evaluate():
    model.eval()                      # Set model to evaluation mode (no dropout, batchnorm freezes)
    correct = 0
    total = 0

    # Disable gradient tracking to speed up inference
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            logits = model(x)               # Forward pass
            pred = logits.argmax(dim=1)     # Get class with highest score
            correct += (pred == y).sum().item()
            total += y.size(0)

    # Calculate and print accuracy
    acc = 100.0 * correct / total
    print(f"Test accuracy: {acc:.2f}%")

# ------------------------------
# Main training loop
# ------------------------------
for epoch in range(1, EPOCHS + 1):
    train_epoch(epoch)    # Train for one epoch
    evaluate()            # Evaluate on test data after each epoch
