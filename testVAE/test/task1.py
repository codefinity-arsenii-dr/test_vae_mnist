from testVAE.utils import display_hint, display_solution, display_check
import torch
import torch.nn as nn


def hint1():
    hint = """
1. The **Encoder** should map 784 → 400 → 400 with `ReLU` activations.
2. The **latent layers** produce `mu` and `log_var`, both from 400 → latent_dim.
3. In `reparameterize()`, use `torch.randn_like(std)` for noise and apply `mu + eps * std`.
4. The **Decoder** mirrors the encoder: latent_dim → 400 → 400 → 784, ending with a `Sigmoid`.
5. Don’t forget to move the model to the selected `device`.
"""
    display_hint(hint)


def solution1():
    code = """
class VAE(nn.Module):
    def __init__(self, latent_dim=20):
        super(VAE, self).__init__()
        
        # Encoder layers
        self.encoder = nn.Sequential(
            nn.Linear(784, 400),
            nn.ReLU(),
            nn.Linear(400, 400),
            nn.ReLU()
        )
        
        # Latent space parameters
        self.fc_mu = nn.Linear(400, latent_dim)
        self.fc_log_var = nn.Linear(400, latent_dim)
        
        # Decoder layers
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 400),
            nn.ReLU(),
            nn.Linear(400, 400),
            nn.ReLU(),
            nn.Linear(400, 784),
            nn.Sigmoid()
        )
    
    def reparameterize(self, mu, log_var):
        # Reparameterization trick: z = mu + sigma * epsilon
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def forward(self, x):
        # Encode
        h = self.encoder(x)
        mu = self.fc_mu(h)
        log_var = self.fc_log_var(h)
        
        # Reparameterize
        z = self.reparameterize(mu, log_var)
        
        # Decode
        recon_x = self.decoder(z)
        
        return recon_x, mu, log_var

# Create model and move to device
model = VAE().to(device)
print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
"""
    display_solution(code)


def check1(model):
    try:
        # Validate layer structure
        encoder_layers = [l for l in model.encoder if isinstance(l, nn.Linear)]
        decoder_layers = [l for l in model.decoder if isinstance(l, nn.Linear)]
        
        enc_ok = encoder_layers[0].in_features == 784 and encoder_layers[-1].out_features == 400
        dec_ok = decoder_layers[0].in_features == model.fc_mu.out_features and decoder_layers[-1].out_features == 784
        
        latent_ok = (
            isinstance(model.fc_mu, nn.Linear) and 
            isinstance(model.fc_log_var, nn.Linear) and
            model.fc_mu.out_features == model.fc_log_var.out_features
        )

        if enc_ok and dec_ok and latent_ok:
            display_check(True, "Correct! Your VAE architecture and reparameterization look great. Here's your first park of the key: AH663T")
        else:
            display_check(False, "Check your encoder/decoder dimensions or latent mappings.")
    except Exception as e:
        display_check(False, f"Error during validation: {e}")
