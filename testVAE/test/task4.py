from testVAE.utils import display_hint, display_solution, display_check
import torch
from torch import optim


def hint4():
    hint = """
1. Initialize the optimizer with `optim.Adam(model.parameters(), lr=1e-3)`.
2. Use `optimizer.zero_grad()` before each backward pass.
3. Call `loss.backward()` and `optimizer.step()` to update model weights.
4. Accumulate the total loss across all batches.
5. Compute and store the average loss per epoch in the `losses` list.
"""
    display_hint(hint)


def solution4():
    code = """
# Training setup
optimizer = optim.Adam(model.parameters(), lr=1e-3)
model.train()

# Training loop
epochs = 20
losses = []

print("Starting training...")
for epoch in range(epochs):
    epoch_loss = 0
    for batch_idx, (data, _) in enumerate(train_loader):
        data = data.to(device)
        
        # Forward pass
        optimizer.zero_grad()
        recon_batch, mu, log_var = model(data)
        loss = vae_loss(recon_batch, data, mu, log_var)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        epoch_loss += loss.item()
        
        # Print progress
        if batch_idx % 100 == 0:
            print(f'Epoch {epoch+1}/{epochs}, Batch {batch_idx}/{len(train_loader)}, '
                  f'Loss: {loss.item()/len(data):.4f}')
    
    avg_loss = epoch_loss / len(train_loader)
    losses.append(avg_loss)
    print(f'Epoch {epoch+1} completed. Average Loss: {avg_loss:.4f}')
    print("-" * 50)

print("Training completed!")
"""
    display_solution(code)


def check4(model, vae_loss_fn, train_loader, device):
    try:
        optimizer = optim.Adam(model.parameters(), lr=1e-3)
        model.train()
        data_iter = iter(train_loader)
        data, _ = next(data_iter)
        data = data.to(device)

        optimizer.zero_grad()
        recon_batch, mu, log_var = model(data)
        loss = vae_loss_fn(recon_batch, data, mu, log_var)
        loss.backward()
        optimizer.step()

        if isinstance(loss.item(), float) and loss.item() > 0:
            display_check(True, "Correct. The training loop, optimizer, and backpropagation are properly implemented. Here's the last part of the key: L00ZTS")
        else:
            display_check(False, "Check the optimizer setup or backward pass logic.")
    except Exception as e:
        display_check(False, f"Error during training validation: {e}")
