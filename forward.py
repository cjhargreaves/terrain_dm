from data import make_heightmaps

import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

timestep_rule = 1000


def linear_beta_schedule(timesteps):
    beta_start = 0.0001
    beta_end = 0.02
    return torch.linspace(beta_start, beta_end, timesteps)

def extract(coefficients, timesteps, image_shape):
    batch_size = image_shape[0]

    values = []

    for i in range(batch_size):
        step = timesteps[i].item()
        value = coefficients[step]
        values.append(value)

    values = torch.stack(values)
    values = values.reshape(batch_size, 1, 1, 1)
    values = values.to(timesteps.device)

    return values

def q_sample(x_start, steps, noise=None):
    if noise is None:
        noise = torch.randn_like(x_start)

    sqrt_alphas_cumprod_t = extract(
            sqrt_alphas_cumprod, 
            steps, 
            x_start.shape
    )

    sqrt_one_minus_alphas_cumprod_t = extract(
            sqrt_one_minus_alphas_cumprod,
            steps,
            x_start.shape
    )

    noisy_sample = (sqrt_alphas_cumprod_t * x_start) +(sqrt_one_minus_alphas_cumprod_t * noise)
    return noisy_sample

def heightmap_to_tensor(heightmap):
    tensor = torch.tensor(heightmap, dtype=torch.float32)
    tensor = (tensor - tensor.min()) / (tensor.max() - tensor.min())
    tensor = tensor * 2 - 1
    return tensor.unsqueeze(0).unsqueeze(0)


# variance schedule
betas = linear_beta_schedule(timesteps = timestep_rule)

# alphas
# how much of the map survies one step
alphas = 1. - betas
alphas_cumprod = torch.cumprod(alphas, dim=0)
alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)
sqrt_recip_alphas = torch.sqrt(1.0 / alphas)

# diffusion calculations
sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
sqrt_one_minus_alphas_cumprod = torch.sqrt(1. - alphas_cumprod)

# posterior calculation q(x_{t-1} | x_t, x_0)
posterior_variance = betas * (1. - alphas_cumprod_prev) / (1. - alphas_cumprod)

if __name__ == "__main__":

    x_start = heightmap_to_tensor(make_heightmaps())
    steps = [0, 100, 250, 300, 450, 999]

    fig, axes = plt.subplots(1, len(steps), figsize=(15, 3))

    for ax, step in zip(axes, steps):
        x_noise = q_sample(x_start, torch.tensor([step]))

        ax.imshow(x_noise.squeeze().numpy(), cmap="terrain", vmin=-1, vmax=1)
        ax.set_title(f"step {step}")
        ax.axis("off")

    plt.savefig("forward.png")

    


