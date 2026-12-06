"""Export head/tail pairs for split (device <-> server) inference of U-Net-family models.

    python -m edgeseg.split --run runs/kvasir/unet16
Writes deploy/<ds>/<model>/split/head_k.onnx, tail_k.onnx for every encoder level k, plus
split.json with the tensors that cross the network at each split point.

For a U-Net, splitting after encoder level k means sending ALL skip features of levels <= k,
not just the deepest one -- this is why U-Nets are expensive to split, and why the
architecture search should treat skip connections / bottleneck width as network-aware choices.
"""
import argparse
import json
import os

import torch
from torch import nn

from .models import build_model


class Head(nn.Module):
    def __init__(self, m, k):
        super().__init__()
        self.m, self.k = m, k

    def forward(self, x):
        return tuple(self.m.net.encode((x - self.m.mean) / self.m.std, upto=self.k))


class Tail(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, *feats):
        return self.m.net.decode(list(feats))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--out', default='deploy')
    a = ap.parse_args()
    ck = torch.load(os.path.join(a.run, 'best.pt'), map_location='cpu')
    assert ck['model'].startswith('unet'), 'split export implemented for the U-Net family only'
    ds = os.path.basename(os.path.dirname(os.path.normpath(a.run)))
    name = os.path.basename(os.path.normpath(a.run))
    size = ck['size']
    m = build_model(ck['model'], size)
    m.load_state_dict(ck['state_dict'])
    m.eval()
    d = os.path.join(a.out, ds, name, 'split')
    os.makedirs(d, exist_ok=True)
    x = torch.rand(1, 3, size, size)
    info = {'model': name, 'dataset': ds, 'size': size, 'input_bytes_u8': 3 * size * size, 'splits': []}
    import copy
    import onnxruntime as ort
    with torch.no_grad():
        ref = m(x).numpy()
        for k in range(len(m.net.enc)):
            feats = Head(m, k)(x)
            names = [f'f{i}' for i in range(len(feats))]
            hp, tp = os.path.join(d, f'head_{k}.onnx'), os.path.join(d, f'tail_{k}.onnx')
            # export from copies: the legacy exporter's eval-mode passes can alter the module in place
            torch.onnx.export(Head(copy.deepcopy(m), k), x, hp, opset_version=17, dynamo=False,
                              input_names=['input'], output_names=names)
            torch.onnx.export(Tail(copy.deepcopy(m)), feats, tp, opset_version=17, dynamo=False,
                              input_names=names, output_names=['logits'])
            hf = ort.InferenceSession(hp, providers=['CPUExecutionProvider']).run(None, {'input': x.numpy()})
            y = ort.InferenceSession(tp, providers=['CPUExecutionProvider']).run(None, dict(zip(names, hf)))[0]
            assert abs(y - ref).max() < 1e-3, f'split {k} mismatch {abs(y - ref).max()}'
            info['splits'].append({'k': k, 'shapes': [list(f.shape) for f in feats],
                                   'elements': int(sum(f.numel() for f in feats))})
            print(f'split {k}: {len(feats)} tensors, {info["splits"][-1]["elements"] / 1e6:.2f}M values '
                  f'(input image = {3 * size * size / 1e6:.2f}M)')
    json.dump(info, open(os.path.join(d, 'split.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
