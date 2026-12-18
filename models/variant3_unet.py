import torch
import torch.nn as nn

from models.common import StaticEncoder, init_pixelshuffle_convs


class HybridGenerator(nn.Module):
    def __init__(self, in_channels, static_in_channels, out_channels=1):
        super().__init__()
        self.low_enc = nn.Sequential(nn.Conv2d(in_channels, 32, kernel_size=3, padding=1), nn.PReLU())

        self.learned_upscale = nn.Sequential(
            nn.Conv2d(32, 512, kernel_size=3, padding=1), nn.PixelShuffle(4), nn.PReLU(),
            nn.Conv2d(32, 512, kernel_size=3, padding=1), nn.PixelShuffle(4), nn.PReLU()
        )
        self.crop_to_target = nn.Conv2d(32, 64, kernel_size=17, stride=1, padding=0)
        # Static context fused before refinement -- previously ignored by this variant.
        self.static_encoder = StaticEncoder(static_in_channels, 32)
        # No activation on the final conv -- see README.md "Model design notes".
        self.spatial_refine = nn.Sequential(
            nn.Conv2d(64 + 32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32), nn.PReLU(),
            nn.Conv2d(32, out_channels, kernel_size=3, padding=1)
        )
        init_pixelshuffle_convs(self)

    def forward(self, dynamic_in, static_in):
        x = self.low_enc(dynamic_in)
        x = self.learned_upscale(x)
        x = self.crop_to_target(x)
        return self.spatial_refine(torch.cat([x, self.static_encoder(static_in)], dim=1))
