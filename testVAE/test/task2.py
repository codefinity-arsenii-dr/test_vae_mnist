from testVAE.utils import display_hint, display_solution, display_check
import torch
import torch.nn.functional as F


def hint2():
    hint = """
1. Use `F.binary_cross_entropy(recon_x, x, reduction='sum')` for the reconstruction loss.
2. For the KL Divergence, apply the formula: `-0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp())`.
3. Return the total as `BCE + KLD`.
4. Generate random normalized input with `torch.rand(10, 784)` to test the function.
"""
    display_hint(hint)


def solution2():
    code = """
def vae_loss(recon_x, x, mu, log_var):
    \"\"\"VAE loss = BCE + KL Divergence\"\"\"
    # Reconstruction loss (Binary Cross Entropy)
    BCE = F.binary_cross_entropy(recon_x, x, reduction='sum')
    
    # KL Divergence loss
    KLD = -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp())
    
    # Total loss
    return BCE + KLD

# Test the loss function with normalized data (values between 0 and 1)
x = torch.rand(10, 784).to(device)  # Use torch.rand() instead of torch.randn()
recon_x, mu, log_var = model(x)
loss = vae_loss(recon_x, x, mu, log_var)
print(f"Sample loss: {loss.item():.2f}")
"""
    display_solution(code)


def check2(vae_loss_fn):
    try:
        # Create dummy data
        x = torch.rand(10, 784)
        recon_x = torch.rand(10, 784)
        mu = torch.zeros(10, 20)
        log_var = torch.zeros(10, 20)
        
        loss = vae_loss_fn(recon_x, x, mu, log_var)
        
        if isinstance(loss, torch.Tensor) and loss.dim() == 0 and loss.item() > 0:
            display_check(True, "Correct. The loss function combines BCE and KL Divergence properly. Here's the second part of the key: L9S99S")
        else:
            display_check(False, "The loss function output seems incorrect. Check the BCE or KLD calculation.")
    except Exception as e:
        display_check(False, f"Error during loss validation: {e}")
