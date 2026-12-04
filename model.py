import math
import torch
import torch.nn as nn

from layers import (
    ResBlock,
    LinearAttention,
    SpatialAttention,
    PreNorm,
    Residual,
    Downsample,
    Upsample,
    SinusoidalPositionEmbeddings,
)


class Unet(nn.Module):
    def __init__(
        self,
        dim,
        init_dim=None,
        out_dim=None,
        dim_mults=(1, 2, 4, 8),
        channels=3,
        self_condition=False,
        resnet_block_groups=4,
    ):
        super().__init__()

        self.channels = channels
        self.self_condition = self_condition
        input_channels = channels * (2 if self_condition else 1)

        if init_dim is None:
            init_dim = dim

        self.init_conv = nn.Conv2d(input_channels, init_dim, 1)

        channel_sizes = [init_dim]
        for mult in dim_mults:
            channel_sizes.append(dim * mult)

        channel_pairs = list(zip(channel_sizes[:-1], channel_sizes[1:]))

        time_emb_dim = dim * 4

        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(dim),
            nn.Linear(dim, time_emb_dim),
            nn.GELU(),
            nn.Linear(time_emb_dim, time_emb_dim),
        )

        self.downs = nn.ModuleList([])
        self.ups = nn.ModuleList([])
        num_levels = len(channel_pairs)

        for level, (in_channels, out_channels) in enumerate(channel_pairs):
            is_last = level == num_levels - 1

            if is_last:
                downsample = nn.Conv2d(in_channels, out_channels, 3, padding=1)
            else:
                downsample = Downsample(in_channels, out_channels)

            self.downs.append(
                nn.ModuleList(
                    [
                        ResBlock(in_channels, in_channels, time_emb_dim=time_emb_dim, groups=resnet_block_groups),
                        ResBlock(in_channels, in_channels, time_emb_dim=time_emb_dim, groups=resnet_block_groups),
                        Residual(PreNorm(in_channels, LinearAttention(in_channels))),
                        downsample,
                    ]
                )
            )

        mid_channels = channel_sizes[-1]
        self.mid_block1 = ResBlock(mid_channels, mid_channels, time_emb_dim=time_emb_dim, groups=resnet_block_groups)
        self.mid_attention = Residual(PreNorm(mid_channels, SpatialAttention(mid_channels)))
        self.mid_block2 = ResBlock(mid_channels, mid_channels, time_emb_dim=time_emb_dim, groups=resnet_block_groups)

        for level, (in_channels, out_channels) in enumerate(reversed(channel_pairs)):
            is_last = level == num_levels - 1

            if is_last:
                upsample = nn.Conv2d(out_channels, in_channels, 3, padding=1)
            else:
                upsample = Upsample(out_channels, in_channels)

            self.ups.append(
                nn.ModuleList(
                    [
                        ResBlock(out_channels + in_channels, out_channels, time_emb_dim=time_emb_dim, groups=resnet_block_groups),
                        ResBlock(out_channels + in_channels, out_channels, time_emb_dim=time_emb_dim, groups=resnet_block_groups),
                        Residual(PreNorm(out_channels, LinearAttention(out_channels))),
                        upsample,
                    ]
                )
            )

        if out_dim is None:
            out_dim = channels
        self.out_dim = out_dim

        self.final_res_block = ResBlock(init_dim * 2, dim, time_emb_dim=time_emb_dim, groups=resnet_block_groups)
        self.final_conv = nn.Conv2d(dim, out_dim, 1)

    def forward(self, features, time, self_cond=None):
        if self.self_condition:
            if self_cond is None:
                self_cond = torch.zeros_like(features)
            features = torch.cat((self_cond, features), dim=1)

        features = self.init_conv(features)
        init_features = features.clone()

        time_emb = self.time_mlp(time)

        skips = []

        for block1, block2, attention, downsample in self.downs:
            features = block1(features, time_emb)
            skips.append(features)

            features = block2(features, time_emb)
            features = attention(features)
            skips.append(features)

            features = downsample(features)

        features = self.mid_block1(features, time_emb)
        features = self.mid_attention(features)
        features = self.mid_block2(features, time_emb)

        for block1, block2, attention, upsample in self.ups:
            features = torch.cat((features, skips.pop()), dim=1)
            features = block1(features, time_emb)

            features = torch.cat((features, skips.pop()), dim=1)
            features = block2(features, time_emb)
            features = attention(features)

            features = upsample(features)

        features = torch.cat((features, init_features), dim=1)

        features = self.final_res_block(features, time_emb)
        return self.final_conv(features)
