import torch
import torch.nn as nn

from models.common import StaticEncoder, init_pixelshuffle_convs


class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.PReLU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels)
        )
    def forward(self, x): return x + self.block(x)


class SRGANGenerator(nn.Module):
    def __init__(self, in_channels, static_in_channels, out_channels=1, num_res_blocks=8):
        super().__init__()
        self.conv1 = nn.Sequential(nn.Conv2d(in_channels, 64, kernel_size=3, padding=1), nn.PReLU())
        self.res_blocks = nn.Sequential(*[ResidualBlock(64) for _ in range(num_res_blocks)])

        # Progressive sub-pixel upscaling: 9x9 -> 36x36 -> 144x144
        self.upscale = nn.Sequential(
            nn.Conv2d(64, 1024, kernel_size=3, padding=1), nn.PixelShuffle(4), nn.PReLU(),
            nn.Conv2d(64, 1024, kernel_size=3, padding=1), nn.PixelShuffle(4), nn.PReLU()
        )
        # Valid 17x17 conv: 144 -> 128, the inner footprint the dataset's fine grid matches.
        self.final_crop = nn.Sequential(nn.Conv2d(64, 64, kernel_size=17, padding=0), nn.PReLU())
        # Static context (terrain, coast, lat/lon, season) fused at full resolution --
        # previously ignored entirely by this variant.
        self.static_encoder = StaticEncoder(static_in_channels, 32)
        self.fuse = nn.Sequential(
            nn.Conv2d(64 + 32, 64, kernel_size=3, padding=1), nn.PReLU(),
            nn.Conv2d(64, out_channels, kernel_size=3, padding=1),
        )
        # No output activation -- see README.md "Model design notes".
        init_pixelshuffle_convs(self)

    def forward(self, dynamic_in, static_in):
        x = self.conv1(dynamic_in)
        x = self.res_blocks(x) + x
        x = self.final_crop(self.upscale(x))
        return self.fuse(torch.cat([x, self.static_encoder(static_in)], dim=1))
