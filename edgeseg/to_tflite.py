"""Convert a checkpoint to LiteRT/TFLite (Android phones, Raspberry Pi). Runs in the separate
`edgeseg-tflite` env (litert-torch pins its own torch):

    /mnt/data/Application/miniconda3/envs/edgeseg-tflite/bin/python -m edgeseg.to_tflite --run runs/kvasir/unext

Writes deploy/<ds>/<model>/tfl_fp32.tflite and tfl_int8.tflite (PT2E static, per-channel, calibrated
on train images). I/O is channel-last (1,H,W,3) -> (1,H,W,1): what mobile GPU delegates prefer.
"""
import argparse
import json
import os

import numpy as np
import torch

from .data import load_split
from .models import build_model


def main():
    import litert_torch
    from litert_torch.quantize import pt2e_quantizer
    from litert_torch.quantize.quant_config import QuantConfig
    from torchao.quantization.pt2e import quantize_pt2e

    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--calib', type=int, default=64)
    ap.add_argument('--out', default='deploy')
    a = ap.parse_args()

    ck = torch.load(os.path.join(a.run, 'best.pt'), map_location='cpu')
    ds = os.path.basename(os.path.dirname(os.path.normpath(a.run)))
    name = os.path.basename(os.path.normpath(a.run))
    size = ck['size']
    model = build_model(ck['model'], size)
    model.load_state_dict(ck['state_dict'])
    model = litert_torch.to_channel_last_io(model.eval(), args=[0], outputs=[0]).eval()
    d = os.path.join(a.out, ds, name)
    os.makedirs(d, exist_ok=True)
    args = (torch.rand(1, size, size, 3),)
    status = {}

    try:
        litert_torch.convert(model, args).export(os.path.join(d, 'tfl_fp32.tflite'))
        status['tfl_fp32'] = 'ok'
    except Exception as e:
        status['tfl_fp32'] = repr(e)[:500]

    try:
        imgs, _, _ = load_split(ds, 'train', size)
        idx = np.random.default_rng(0).choice(len(imgs), min(a.calib, len(imgs)), replace=False)
        q = pt2e_quantizer.PT2EQuantizer().set_global(
            pt2e_quantizer.get_symmetric_quantization_config(is_per_channel=True))
        m = torch.export.export(model, args).module()
        m = quantize_pt2e.prepare_pt2e(m, q)
        with torch.no_grad():
            for i in idx:
                m(torch.from_numpy(imgs[i][None].astype(np.float32) / 255))
        m = quantize_pt2e.convert_pt2e(m, fold_quantize=False)
        litert_torch.convert(m, args, quant_config=QuantConfig(pt2e_quantizer=q)).export(
            os.path.join(d, 'tfl_int8.tflite'))
        status['tfl_int8'] = 'ok'
    except Exception as e:
        status['tfl_int8'] = repr(e)[:500]

    print(json.dumps({'run': a.run, **status}))
    json.dump(status, open(os.path.join(d, 'tflite.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
