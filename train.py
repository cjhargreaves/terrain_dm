import os
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from data import make_heightmaps
from forward import q_sample, heightmap_to_tensor, timestep_rule
from model import Unet

DATASET_SIZE = 1000
DATASET_PATH = "heightmaps.pt"
BATCH_SIZE = 16
EPOCHS = 20
LEARNING_RATE = 2e-4
CHECKPOINT_PATH = "model.pt"


def build_dataset():
    if os.path.exists(DATASET_PATH):
        return torch.load(DATASET_PATH)

    heightmaps = []
    for i in range(DATASET_SIZE):
        heightmaps.append(heightmap_to_tensor(make_heightmaps()).squeeze(0))
        if (i + 1) % 100 == 0:
            print(f"generated {i + 1}/{DATASET_SIZE} heightmaps")

    heightmaps = torch.stack(heightmaps)
    torch.save(heightmaps, DATASET_PATH)
    return heightmaps


def compute_loss(model, clean_maps, steps):
    noise = torch.randn_like(clean_maps)
    noisy_maps = q_sample(clean_maps, steps, noise)
    predicted_noise = model(noisy_maps, steps)
    return F.mse_loss(predicted_noise, noise)


def train():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")

    heightmaps = build_dataset()
    print(f"dataset: {tuple(heightmaps.shape)}")
    loader = DataLoader(TensorDataset(heightmaps), batch_size=BATCH_SIZE, shuffle=True)

    model = Unet(dim=32, channels=1, dim_mults=(1, 2, 4)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    for epoch in range(EPOCHS):
        total_loss = 0.0

        for (clean_maps,) in loader:
            clean_maps = clean_maps.to(device)
            steps = torch.randint(0, timestep_rule, (clean_maps.shape[0],), device=device)

            loss = compute_loss(model, clean_maps, steps)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(f"epoch {epoch + 1}/{EPOCHS}  loss {total_loss / len(loader):.4f}")

    torch.save(model.state_dict(), CHECKPOINT_PATH)
    print(f"saved {CHECKPOINT_PATH}")


if __name__ == "__main__":
    train()
