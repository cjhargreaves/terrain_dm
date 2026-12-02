import math
import torch
import torch.nn as nn





# allows us to represent a single timestep as a vector of dim d
# this is to be able to distinguish between stages of diffusion
class SinusoidalPositionEmbeddings(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim


    def forward(self, time):
        device = time.device
        half_dim = self.dim // 2
        const = math.log(10000) / (half_dim - 1)
        
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -const)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)

        return embeddings


# ReLU(x) = max(0, x)
# SiLU(x) = x * sigmoid(x)
class Block(nn.Module):
    def __init__(self, in_channels, out_channels, groups=8):
        super().__init__()
        
        self.conv = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.norm = nn.GroupNorm(groups, out_channels)
        self.act = nn.SiLU()

    def forward(self, features, time_scale_shift=None):
        features = self.conv(features)
        features = self.norm(features)

        if time_scale_shift is not None:
            scale, shift = time_scale_shift
            features = features * (scale + 1) + shift

        features = self.act(features)
        return features


class ResBlock(nn.Module):
    def __init__(self, in_channels, out_channels, time_emb_dim=None, groups=8)  :
        super().__init__()

        if time_emb_dim is not None:
            self.time_mlp = nn.Sequential(
                    nn.SiLU(),
                    nn.Linear(time_emb_dim, out_channels * 2)

            )
        else:
            self.time_mlp = None

        self.block1 = Block(in_channels, out_channels, groups=groups)
        self.block2 = Block(in_channels, out_channels, groups=groups)

        if in_channels != out_channels:
            self.res_conv = nn.Conv2d(in_channels, out_channels, 1)
        else:
            self.res_conv = nn.Identity()

    def forward(self, features, time_emb=None):
        time_scale_shift = None

        if self.time_mlp is not None and time_emb is not None:
            time_emb = self.time_mlp(time_emb)
            time_emb = time_emb[:, :, None, None]
            time_scale_shift = time_emb.chunk(2, dim=1)

        output = self.block1(features, time_scale_shift=time_scale_shift)
        output = self.block2(output)

        return output + self.res_conv(features)

