from testVAE.utils import display_hint, display_solution, display_check
import torch
from torch.utils.data import DataLoader
import torchvision
from torchvision import transforms
import matplotlib.pyplot as plt


def hint3():
    hint = """
1. Use `transforms.Compose()` to combine transformations.
2. Apply `transforms.ToTensor()` and `transforms.Lambda(lambda x: x.view(-1))` to flatten the image to 784 elements.
3. Load MNIST with `torchvision.datasets.MNIST`, passing the `transform` to both train and test datasets.
4. Use `DataLoader` with a `batch_size` (e.g., 128), shuffling only the training data.
5. Use `plt.imshow()` to visualize samples reshaped to 28×28.
"""
    display_hint(hint)


def solution3():
    code = """
# Data preprocessing
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Lambda(lambda x: x.view(-1))  # Flatten to 784
])

# Load datasets
train_dataset = torchvision.datasets.MNIST(
    root='./data', train=True, download=True, transform=transform
)
test_dataset = torchvision.datasets.MNIST(
    root='./data', train=False, download=True, transform=transform
)

# Create data loaders
train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True, num_workers=0)
test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False, num_workers=0)

# Print dataset sizes
print(f"Training samples: {len(train_dataset)}")
print(f"Test samples: {len(test_dataset)}")

# Visualize a few samples
fig, axes = plt.subplots(1, 5, figsize=(10, 2))
for i in range(5):
    img, _ = train_dataset[i]
    axes[i].imshow(img.view(28, 28), cmap='gray')
    axes[i].set_title(f'Sample {i+1}')
    axes[i].axis('off')
plt.tight_layout()
plt.show()
"""
    display_solution(code)


def check3(train_dataset, test_dataset, transform):
    try:
        # Check transformation
        test_img, _ = train_dataset[0]
        transform_ok = callable(transform) and test_img.shape[0] == 784

        # Check dataset sizes
        size_ok = len(train_dataset) == 60000 and len(test_dataset) == 10000

        if transform_ok and size_ok:
            display_check(True, "Correct. The MNIST datasets and transformations are properly defined. Here's the next part of the key: D76ASD")
        else:
            display_check(False, "Something is wrong with the transform or dataset sizes.")
    except Exception as e:
        display_check(False, f"Error during dataset validation: {e}")
