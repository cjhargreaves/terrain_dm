import torch
import matplotlib.pyplot as plt

from data import SIZE
from forward import timestep_rule, betas, sqrt_one_minus_alphas_cumprod, sqrt_recip_alphas, posterior_variance
from model import Unet

NUM_SAMPLES = 8
CHECKPOINT_PATH = "model.pt"


@torch.no_grad()
def sample(model, device):
    x = torch.randn(NUM_SAMPLES, 1, SIZE, SIZE, device=device)

    for t in reversed(range(timestep_rule)):
        steps = torch.full((NUM_SAMPLES,), t, device=device)
        predicted_noise = model(x, steps)

        mean = sqrt_recip_alphas[t].item() * (
            x - betas[t].item() / sqrt_one_minus_alphas_cumprod[t].item() * predicted_noise
        )

        if t > 0:
            x = mean + posterior_variance[t].sqrt().item() * torch.randn_like(x)
        else:
            x = mean

    return x


if __name__ == "__main__":

    device = "cuda" 
    model = Unet(dim=32, channels=1, dim_mults=(1, 2, 4)).to(device)
    model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=device))
    model.eval()

    samples = sample(model, device).cpu()

    fig, axes = plt.subplots(2, 4, figsize=(12, 6))
    for ax, heightmap in zip(axes.flat, samples):
        ax.imshow(heightmap[0], cmap="terrain")
        ax.axis("off")
    plt.savefig("samples.png")
    print("saved samples.png")
