"""Device-side client: local vs full-offload vs split inference, measured on real images.

    python -m edge.client --deploy deploy/kvasir/unet16 --data kvasir_256_test.npz \
        --server http://192.168.1.10:8800 --modes local full split:1 split:2 --device-name pi5

For each mode: per-image device compute, encode, network round-trip, server time, payload sizes and
Dice (so JPEG / feature-quantisation losses are visible). Then projects end-to-end latency onto
standard network profiles (NETWORKS) from the measured components:
    e2e = device + encode + RTT + up_bytes/up_bw + server + down_bytes/down_bw
Validate the projection on a real shaped link with scripts/netem.sh.
"""
import argparse
import io
import json
import os
import socket
import statistics
import time
import urllib.request

import numpy as np
from PIL import Image

from edge.metrics import SegMeter
from edge.runtimes import load, preprocess, postprocess
from edge.wire import pack

# name: (uplink Mbit/s, downlink Mbit/s, RTT ms)
NETWORKS = {
    'lan_1g': (900, 900, 1), 'wifi_good': (50, 100, 5), 'wifi_busy': (5, 10, 30),
    '4g': (10, 30, 50), '3g': (1, 2, 150), 'rural_poor': (0.25, 0.5, 300),
}


def post(url, body):
    req = urllib.request.Request(url, data=body, method='POST')
    t = time.perf_counter()
    with urllib.request.urlopen(req, timeout=120) as r:
        out = r.read()
        server_ms = float(r.headers['X-Server-Ms'])
    return out, (time.perf_counter() - t) * 1e3, server_ms


def decode_mask(png):
    return (np.asarray(Image.open(io.BytesIO(png)).convert('L')) > 127).astype(np.uint8)[None]


def run_mode(mode, a, imgs, masks):
    rec, meter = [], SegMeter()
    if mode == 'local':
        run, _ = load(os.path.join(a.deploy, a.local_model), a.threads)
    elif mode.startswith('split:'):
        k = int(mode.split(':')[1])
        head, _ = load(os.path.join(a.deploy, 'split', f'head_{k}.onnx'), a.threads)
        import onnxruntime as ort  # head has several outputs -> use the session directly
        hs = ort.InferenceSession(os.path.join(a.deploy, 'split', f'head_{k}.onnx'),
                                  providers=['CPUExecutionProvider'])
    for img, m in zip(imgs, masks):
        r = {'device_ms': 0.0, 'encode_ms': 0.0, 'rtt_ms': 0.0, 'server_ms': 0.0, 'up_bytes': 0, 'down_bytes': 0}
        if mode == 'local':
            t = time.perf_counter(); pred = postprocess(run(preprocess(img))); r['device_ms'] = (time.perf_counter() - t) * 1e3
        elif mode == 'full':
            t = time.perf_counter(); buf = io.BytesIO(); Image.fromarray(img).save(buf, 'JPEG', quality=a.jpeg_q)
            body = buf.getvalue(); r['encode_ms'] = (time.perf_counter() - t) * 1e3
            out, r['rtt_ms'], r['server_ms'] = post(a.server + '/full', body)
            r['up_bytes'], r['down_bytes'] = len(body), len(out); pred = decode_mask(out)
        else:
            t = time.perf_counter(); feats = hs.run(None, {'input': preprocess(img)}); r['device_ms'] = (time.perf_counter() - t) * 1e3
            t = time.perf_counter(); body = pack(feats); r['encode_ms'] = (time.perf_counter() - t) * 1e3
            out, r['rtt_ms'], r['server_ms'] = post(f'{a.server}/split/{k}', body)
            r['up_bytes'], r['down_bytes'] = len(body), len(out); pred = decode_mask(out)
        r['total_ms'] = r['device_ms'] + r['encode_ms'] + r['rtt_ms']
        meter.update(pred, m[None])
        rec.append(r)
    keys = rec[0].keys()
    summ = {k: statistics.fmean(x[k] for x in rec) for k in keys}
    summ['total_p90_ms'] = sorted(x['total_ms'] for x in rec)[int(0.9 * len(rec))]
    proj = {}
    for net, (up, down, rtt) in NETWORKS.items():
        if mode == 'local':
            proj[net] = summ['device_ms']
        else:
            proj[net] = (summ['device_ms'] + summ['encode_ms'] + rtt + summ['server_ms'] +
                         summ['up_bytes'] * 8 / (up * 1e3) + summ['down_bytes'] * 8 / (down * 1e3))
    return {'mode': mode, **{k: round(v, 3) for k, v in summ.items()}, **meter.result(),
            'projected_e2e_ms': {k: round(v, 2) for k, v in proj.items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--deploy', required=True)
    ap.add_argument('--data', required=True)
    ap.add_argument('--server', default='http://127.0.0.1:8800')
    ap.add_argument('--modes', nargs='+', default=['local', 'full'])
    ap.add_argument('--local-model', default='model_int8.onnx')
    ap.add_argument('--jpeg-q', type=int, default=90)
    ap.add_argument('--threads', type=int, default=0)
    ap.add_argument('--limit', type=int, default=50)
    ap.add_argument('--link', default='as-is', help='label of the real link used (e.g. wifi, netem-4g)')
    ap.add_argument('--device-name', default=socket.gethostname())
    ap.add_argument('--out', default='results')
    a = ap.parse_args()
    z = np.load(a.data)
    imgs, masks = z['imgs'][:a.limit], z['masks'][:a.limit]
    os.makedirs(a.out, exist_ok=True)
    for mode in a.modes:
        r = {'device': a.device_name, 'deploy': a.deploy, 'link': a.link, 'jpeg_q': a.jpeg_q,
             'local_model': a.local_model, **run_mode(mode, a, imgs, masks),
             'timestamp': time.strftime('%Y-%m-%dT%H:%M:%S')}
        with open(os.path.join(a.out, f'offload_{a.device_name}.jsonl'), 'a') as f:
            f.write(json.dumps(r) + '\n')
        print(json.dumps(r), flush=True)


if __name__ == '__main__':
    main()
