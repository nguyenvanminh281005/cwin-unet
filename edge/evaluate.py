"""Accuracy of a deployed model (fp32 / fp16 / int8, any runtime) on a test-split npz.

    python -m edge.evaluate --model deploy/kvasir/unext/model_int8.onnx --data cache/kvasir_256_test.npz
Runs on the edge device itself, so the number reflects that device's kernels.
"""
import argparse
import json

import numpy as np

from edge.metrics import SegMeter
from edge.runtimes import load, preprocess, postprocess


def evaluate(model_path, data_path, threads=0, ov_device='CPU', limit=None):
    z = np.load(data_path)
    imgs, masks = z['imgs'], z['masks']
    if limit:
        imgs, masks = imgs[:limit], masks[:limit]
    run, rt = load(model_path, threads, ov_device)
    meter = SegMeter()
    for img, m in zip(imgs, masks):  # batch 1: the deployment setting
        meter.update(postprocess(run(preprocess(img))), m[None])
    return {**meter.result(), 'runtime': rt}


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True, nargs='+')
    ap.add_argument('--data', required=True)
    ap.add_argument('--threads', type=int, default=0)
    ap.add_argument('--ov-device', default='CPU')
    ap.add_argument('--limit', type=int)
    a = ap.parse_args()
    for m in a.model:
        print(json.dumps({'model': m, **evaluate(m, a.data, a.threads, a.ov_device, a.limit)}))
