"""Plain U-Net (Ronneberger et al.) with configurable width/depth.

Bilinear upsampling + conv (exports to plain Resize/Conv, quantises cleanly).
`encode()` / `decode()` are exposed so the network-offloading study can split the
model at any encoder level and measure what has to be sent over the network.
"""
import torch
from torch import nn
import torch.nn.functional as F


def double_conv(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class UNet(nn.Module):
    def __init__(self, num_classes=1, in_ch=3, base=32, depth=4):
        super().__init__()
        ch = [base * 2 ** i for i in range(depth + 1)]
        self.enc = nn.ModuleList([double_conv(in_ch, ch[0])] +
                                 [double_conv(ch[i], ch[i + 1]) for i in range(depth)])
        self.dec = nn.ModuleList([double_conv(ch[i + 1] + ch[i], ch[i]) for i in reversed(range(depth))])
        self.head = nn.Conv2d(ch[0], num_classes, 1)

    def encode(self, x, upto=None):
        """Run encoder levels [0, upto]; returns list of features (skips + deepest)."""
        feats = []
        for i, e in enumerate(self.enc):
            if upto is not None and i > upto:
                break
            x = e(x if i == 0 else F.max_pool2d(x, 2))
            feats.append(x)
        return feats

    def decode(self, feats):
        feats = list(feats)
        for i in range(len(feats), len(self.enc)):  # finish the encoder if it was split early
            feats.append(self.enc[i](F.max_pool2d(feats[-1], 2)))
        x = feats[-1]
        for d, skip in zip(self.dec, reversed(feats[:-1])):
            x = F.interpolate(x, size=skip.shape[-2:], mode='bilinear', align_corners=False)
            x = d(torch.cat([x, skip], 1))
        return self.head(x)

    def forward(self, x):
        return self.decode(self.encode(x))
