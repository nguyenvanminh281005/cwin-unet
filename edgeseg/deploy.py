"""Export a trained checkpoint to edge formats and post-training-quantise it.

    python -m edgeseg.deploy --run runs/kvasir/unext            # all formats
    python -m edgeseg.deploy --run runs/kvasir/unext --formats onnx ort_int8

Produces deploy/<dataset>/<model>/:
  model_fp32.onnx       ONNX opset 17, static 1x3xHxW, input float [0,1]
  model_int8.onnx       ONNX Runtime static PTQ, QDQ, per-channel weights, calibrated on train images
  ov_fp32.xml/.bin      OpenVINO IR
  ov_fp16.xml/.bin      OpenVINO IR, fp16 weights
  ov_int8.xml/.bin      OpenVINO NNCF PTQ (INT8)
  deploy.json           accuracy of every variant on the test split (measured here, CPU)
"""
import argparse
import copy
import json
import os
import time

import numpy as np
import torch

from edge.evaluate import evaluate
from .data import load_split
from .models import build_model

ALL = ['onnx', 'ort_int8', 'ov_fp32', 'ov_fp16', 'ov_int8']


def calib_images(ds, size, n=128, seed=0):
    imgs, _, _ = load_split(ds, 'train', size)
    idx = np.random.default_rng(seed).choice(len(imgs), min(n, len(imgs)), replace=False)
    return [np.ascontiguousarray(imgs[i].transpose(2, 0, 1)[None], dtype=np.float32) / 255 for i in idx]


def export_onnx(model, size, path):
    x = torch.rand(1, 3, size, size)
    # export a copy: the legacy exporter's eval-mode passes can alter the module in place
    torch.onnx.export(copy.deepcopy(model), x, path, opset_version=17, dynamo=False,
                      input_names=['input'], output_names=['logits'], do_constant_folding=True)
    import onnxruntime as ort
    s = ort.InferenceSession(path, providers=['CPUExecutionProvider'])
    with torch.no_grad():
        ref = model(x).numpy()
    diff = float(np.abs(s.run(None, {'input': x.numpy()})[0] - ref).max())
    assert diff < 1e-3, f'ONNX mismatch {diff}'
    return diff


def ort_int8(fp32, out, calib, method='minmax'):
    from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat,
                                          QuantType, quantize_static)
    from onnxruntime.quantization.shape_inference import quant_pre_process

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.it = iter([{'input': c} for c in calib])

        def get_next(self):
            return next(self.it, None)

    pre = out.replace('.onnx', '_pre.onnx')
    try:
        quant_pre_process(fp32, pre)
    except Exception:  # symbolic shape inference fails on some graphs (e.g. EGE-UNet's Conv1d)
        quant_pre_process(fp32, pre, skip_symbolic_shape=True)
    quantize_static(pre, out, Reader(), quant_format=QuantFormat.QDQ, per_channel=True,
                    activation_type=QuantType.QInt8, weight_type=QuantType.QInt8,
                    calibrate_method={'minmax': CalibrationMethod.MinMax,
                                      'entropy': CalibrationMethod.Entropy,
                                      'percentile': CalibrationMethod.Percentile}[method])
    os.remove(pre)


def ov_export(model, size, d, calib, formats):
    import openvino as ov
    # convert from PyTorch (not from ONNX): NNCF cannot parse some ONNX-imported graphs (Identity nodes)
    m = ov.convert_model(model, example_input=torch.rand(1, 3, size, size), input=[1, 3, size, size])
    if 'ov_fp32' in formats:
        ov.save_model(m, os.path.join(d, 'ov_fp32.xml'), compress_to_fp16=False)
    if 'ov_fp16' in formats:
        ov.save_model(m, os.path.join(d, 'ov_fp16.xml'), compress_to_fp16=True)
    if 'ov_int8' in formats:
        import nncf
        q = nncf.quantize(m, nncf.Dataset(calib), subset_size=len(calib))
        ov.save_model(q, os.path.join(d, 'ov_int8.xml'), compress_to_fp16=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True, help='runs/<dataset>/<model>')
    ap.add_argument('--formats', nargs='+', default=ALL)
    ap.add_argument('--calib', type=int, default=128)
    ap.add_argument('--calib-method', default='minmax', choices=['minmax', 'entropy', 'percentile'])
    ap.add_argument('--out', default='deploy')
    ap.add_argument('--no-eval', action='store_true')
    a = ap.parse_args()

    ck = torch.load(os.path.join(a.run, 'best.pt'), map_location='cpu')
    ds = os.path.basename(os.path.dirname(os.path.normpath(a.run)))
    name = os.path.basename(os.path.normpath(a.run))
    size = ck['size']
    model = build_model(ck['model'], size)
    model.load_state_dict(ck['state_dict'])
    model.eval()

    d = os.path.join(a.out, ds, name)
    os.makedirs(d, exist_ok=True)
    fp32 = os.path.join(d, 'model_fp32.onnx')
    info = {'dataset': ds, 'model': name, 'size': size}
    t = time.time()
    info['onnx_maxdiff'] = export_onnx(model, size, fp32)
    calib = calib_images(ds, size, a.calib)
    info['errors'] = {}
    steps = [('ort_int8', lambda: ort_int8(fp32, os.path.join(d, 'model_int8.onnx'), calib, a.calib_method))]
    steps += [(f, lambda f=f: ov_export(model, size, d, calib, [f])) for f in ('ov_fp32', 'ov_fp16', 'ov_int8')]
    for f, step in steps:
        if f in a.formats:
            try:
                step()
            except Exception as e:  # e.g. NNCF cannot parse some graphs; record and continue
                info['errors'][f] = repr(e)[:500]
                print(f'  !! {f} failed: {repr(e)[:200]}', flush=True)
    info['export_s'] = round(time.time() - t, 1)

    if not a.no_eval:
        test = os.path.join('cache', f'{ds}_{size}_test.npz')
        info['eval'] = {}
        for f in sorted(os.listdir(d)):
            if f.endswith('.onnx') or f.endswith('.xml'):
                r = evaluate(os.path.join(d, f), test)
                info['eval'][f] = r
                print(f'  {ds}/{name}/{f:18s} dice {r["dice"]:.4f} iou {r["iou"]:.4f}', flush=True)
    json.dump(info, open(os.path.join(d, 'deploy.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
