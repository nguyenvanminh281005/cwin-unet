"""Model registry. Every model takes float RGB in [0,1] (N,3,H,W) and returns logits (N,1,H,W).

ImageNet normalisation is baked into the graph (`Normalized`), so an edge device only has to
convert uint8 -> float/255. In train mode a model may return (logits, [aux_logits...]).
"""
import torch
from torch import nn

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


class Normalized(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net
        self.register_buffer('mean', torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor(STD).view(1, 3, 1, 1))

    def forward(self, x):
        return self.net((x - self.mean) / self.std)


def _smp(encoder, weights='imagenet'):
    import segmentation_models_pytorch as smp
    return smp.Unet(encoder_name=encoder, encoder_weights=weights, classes=1,
                    decoder_channels=(128, 64, 32, 16, 8) if 'mobilenet' in encoder else (256, 128, 64, 32, 16))


def _build(name, size):
    if name.startswith('unet'):  # unet32, unet16, unet8
        from .unet import UNet
        return UNet(base=int(name[4:]))
    if name == 'unext':
        from .unext import UNext
        return UNext(num_classes=1, img_size=size)
    if name == 'egeunet':
        from .egeunet import EGEUNet
        return EGEUNet(num_classes=1)
    if name == 'smp_mbv2':           # U-Net, MobileNetV2 encoder (ImageNet)
        return _smp('mobilenet_v2')
    if name == 'smp_mnv4s':          # U-Net, MobileNetV4-conv-small encoder (timm, ImageNet)
        return _smp('tu-mobilenetv4_conv_small.e2400_r224_in1k')
    if name == 'smp_r34':            # heavier reference: U-Net ResNet34 (ImageNet)
        return _smp('resnet34')
    raise ValueError(f'unknown model {name}')


MODELS = ['unet32', 'unet16', 'unet8', 'unext', 'egeunet', 'smp_mbv2', 'smp_mnv4s', 'smp_r34']


def build_model(name, size=256):
    return Normalized(_build(name, size))
