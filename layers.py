import math
import torch
import torch.nn as nn

from inspect import isfunction


# helpers

class Residual(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x, *args, **kwargs):
        return self.fn(x, *args, **kwargs) + x


# upsample

# scale_factor doubles the height and width
# kernel_size of 3
def Upsample(in_channels, out_channels):
    return nn.Sequential(
        nn.Upsample(scale_factor=2, mode="nearest"),
        nn.Conv2d(in_channels, out_channels, 3, padding=1),
    )

# PixelUnshuffle splits each 2x2 patch into 4 channels
def Downsample(in_channels, out_channels):
    return nn.Sequential(
        nn.PixelUnshuffle(2),
        nn.Conv2d(in_channels * 4, out_channels, 1),
    )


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
        self.block2 = Block(out_channels, out_channels, groups=groups)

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

# attention
class SelfAttention(nn.Module):
    def __init__(self, in_features, out_features, heads=4):
        super().__init__()

        self.out_features = out_features
        self.heads = heads
        self.head_dim = out_features // heads

        self.to_q = nn.Linear(in_features, out_features, False)
        self.to_k = nn.Linear(in_features, out_features, False)
        self.to_v = nn.Linear(in_features, out_features, False)
    
    def forward(self, x):
        batch, tokens, features = x.shape

        q = self.to_q(x)
        k = self.to_k(x)
        v = self.to_v(x)

        q = q.reshape(batch, tokens, self.heads, self.head_dim).transpose(1, 2)
        k = k.reshape(batch, tokens, self.heads, self.head_dim).transpose(1, 2)
        v = v.reshape(batch, tokens, self.heads, self.head_dim).transpose(1, 2)

        # QK^T
        scores = q @ k.mT
        scores = scores / math.sqrt(self.out_features)
        weights = torch.softmax(scores, dim=-1)

        output = weights @ v
        output = output.reshape(batch, tokens, self.heads, self.head_dim).transpose(1, 2)

        return output

class SpatialAttention(nn.Module):
    def __init__(self, in_channels):
        super().__init__()

        self.attention = SelfAttention(
            in_features = in_channels,
            out_features = in_channels
        )

    
    def forward(self, x):
        batch, channels, height, width = x.shape

        x_seq = x.flatten(2).transpose(1, 2)

        output = self.attention(x_seq)
        output = output.transpose(1, 2)
        output = output.reshape(batch, channels, height, width)
        return output

# high resolution feature maps can contain many spatial positions
# for an image map with N = H x W
# the matrix has N x N entries

# dim_head - feature dim or each head
class LinearAttention(nn.Module):
    def __init__(self, in_channels, heads=4, dim_head=32):
        super().__init__()

        self.scale = dim_head**-0.5
        self.heads = heads
        self.dim_head = dim_head
        inner_dim = heads * dim_head
        
        self.to_qkv = nn.Conv2d(in_channels, inner_dim * 3, 1, bias=False)
        self.to_out = nn.Sequential(
                nn.Conv2d(inner_dim, in_channels, 1),
                nn.GroupNorm(1, in_channels)
            )
    
    def forward(self, x):
        b, c, h, w = x.shape
        q, k, v = self.to_qkv(x).chunk(3, dim=1)

        q = q.reshape(b, self.heads, self.dim_head, h*w)
        k = k.reshape(b, self.heads, self.dim_head, h*w)
        v = v.reshape(b, self.heads, self.dim_head, h*w)



        q = q.softmax(dim=-2)
        k = k.softmax(dim=-1)

        q = q * self.scale
        context = k @ v.transpose(-1, -2)

        output = context.transpose(-1, -2) @ q
        output = output.reshape(b, self.heads * self.dim_head, h, w)
        return self.to_out(output)


class PreNorm(nn.Module):
    def __init__(self, in_channels, fn):
        super().__init__()
        
        self.fn = fn
        self.norm = nn.GroupNorm(1, in_channels)

    def forward(self, x):
        x = self.norm(x)
        return self.fn(x)

