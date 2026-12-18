import torch
import torch.nn as nn
import torch.nn.functional as F

# Total upsampling of the PixelShuffle generators (4 x 4). The dataset's fine
# grid is defined from the same number (patch.upsample_factor), so the coarse
# grid upsampled by this factor and center-cropped lands exactly on it.
UPSAMPLE_FACTOR = 16


def upsample_coarse(coarse, fine_hw, factor=UPSAMPLE_FACTOR):
    """Bilinear-upsample a coarse [B, C, h, w] field onto the fine grid, ALIGNED
    with it: upsample by `factor` (cell-centered, align_corners=False) and
    center-crop to fine_hw -- the same footprint the PixelShuffle generators'
    9 -> 144 -> crop-8 -> 128 path produces. (Interpolating straight to 128x128
    would stretch the coarse patch over the fine grid's smaller footprint.)"""
    up = F.interpolate(coarse, scale_factor=factor, mode="bilinear", align_corners=False)
    top = (up.shape[-2] - fine_hw[0]) // 2
    left = (up.shape[-1] - fine_hw[1]) // 2
    return up[..., top:top + fine_hw[0], left:left + fine_hw[1]]


def icnr_(conv, upscale=4, init=nn.init.kaiming_normal_):
    """ICNR init (Aitken et al. 2017) for a conv feeding PixelShuffle(upscale):
    every group of upscale^2 output channels starts identical, so the shuffle
    initially behaves like nearest-neighbour upsampling instead of producing
    checkerboard artifacts (seen as blocky blobs in the DJF predictions)."""
    out_ch, in_ch, kh, kw = conv.weight.shape
    sub = torch.empty(out_ch // (upscale ** 2), in_ch, kh, kw)
    init(sub)
    with torch.no_grad():
        conv.weight.copy_(sub.repeat_interleave(upscale ** 2, dim=0))
        if conv.bias is not None:
            conv.bias.zero_()


def init_pixelshuffle_convs(module, upscale=4):
    """Apply ICNR to every conv that directly precedes a PixelShuffle in a Sequential."""
    for seq in module.modules():
        if isinstance(seq, nn.Sequential):
            layers = list(seq)
            for a, b in zip(layers, layers[1:]):
                if isinstance(a, nn.Conv2d) and isinstance(b, nn.PixelShuffle):
                    icnr_(a, upscale=b.upscale_factor)


class StaticEncoder(nn.Module):
    """Encodes the fine-grid static context (elevation, land mask, lat/lon, day
    of year) so a generator can place rain relative to coast and terrain."""

    def __init__(self, in_channels, out_channels=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1), nn.LeakyReLU(0.2),
            nn.Conv2d(32, out_channels, kernel_size=3, padding=1), nn.LeakyReLU(0.2),
        )

    def forward(self, x):
        return self.net(x)
