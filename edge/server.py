"""Inference server for the offloading experiments (runs on the hospital server / workstation / PC).

    python -m edge.server --deploy deploy/kvasir/unet16 --port 8800

Endpoints (POST, body = payload, response = PNG mask, header X-Server-Ms = decode+infer+encode time):
  /full            body = JPEG/PNG image                      -> full model on server
  /split/<k>       body = packed int8 features (edge.wire)    -> tail_k on server
Needs: numpy, pillow, onnxruntime.
"""
import argparse
import io
import os
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
from PIL import Image

from edge.runtimes import load, preprocess
from edge.wire import unpack


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--deploy', required=True, help='deploy/<ds>/<model> directory')
    ap.add_argument('--model', default='model_fp32.onnx')
    ap.add_argument('--port', type=int, default=8800)
    ap.add_argument('--threads', type=int, default=0)
    a = ap.parse_args()

    full, rt = load(os.path.join(a.deploy, a.model), a.threads)
    tails = {}
    sd = os.path.join(a.deploy, 'split')
    if os.path.isdir(sd):
        import onnxruntime as ort
        for f in sorted(os.listdir(sd)):
            if f.startswith('tail_'):
                tails[int(f[5:-5])] = ort.InferenceSession(os.path.join(sd, f), providers=['CPUExecutionProvider'])
    print(f'serving {a.deploy} ({rt}); split tails: {sorted(tails)} on :{a.port}', flush=True)

    class H(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = self.rfile.read(int(self.headers['Content-Length']))
            t = time.perf_counter()
            if self.path == '/full':
                img = np.asarray(Image.open(io.BytesIO(body)).convert('RGB'))
                logits = full(preprocess(img))
            elif self.path.startswith('/split/'):
                k = int(self.path.rsplit('/', 1)[1])
                s = tails[k]
                feats = unpack(body)
                logits = s.run(None, {i.name: f for i, f in zip(s.get_inputs(), feats)})[0]
            else:
                self.send_error(404)
                return
            buf = io.BytesIO()
            Image.fromarray((logits[0, 0] > 0).astype(np.uint8) * 255).convert('1').save(buf, 'PNG')
            out = buf.getvalue()
            self.send_response(200)
            self.send_header('Content-Type', 'image/png')
            self.send_header('Content-Length', str(len(out)))
            self.send_header('X-Server-Ms', f'{(time.perf_counter() - t) * 1e3:.3f}')
            self.end_headers()
            self.wfile.write(out)

    ThreadingHTTPServer(('0.0.0.0', a.port), H).serve_forever()


if __name__ == '__main__':
    main()
