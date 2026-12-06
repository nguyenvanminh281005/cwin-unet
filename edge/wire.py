"""Compact wire format for intermediate features: per-tensor affine uint8 quantisation + zlib.

Layout: [n:u8] then per tensor [ndim:u8][dims:u32*ndim][lo:f32][hi:f32][len:u32][zlib(uint8 data)].
"""
import struct
import zlib

import numpy as np


def pack(feats, level=1):
    out = [struct.pack('<B', len(feats))]
    for f in feats:
        lo, hi = float(f.min()), float(f.max())
        q = np.round((f - lo) / max(hi - lo, 1e-8) * 255).astype(np.uint8)
        z = zlib.compress(q.tobytes(), level)
        out += [struct.pack('<B', f.ndim), struct.pack(f'<{f.ndim}I', *f.shape),
                struct.pack('<ffI', lo, hi, len(z)), z]
    return b''.join(out)


def unpack(buf):
    n, = struct.unpack_from('<B', buf, 0)
    o, feats = 1, []
    for _ in range(n):
        nd, = struct.unpack_from('<B', buf, o); o += 1
        shape = struct.unpack_from(f'<{nd}I', buf, o); o += 4 * nd
        lo, hi, ln = struct.unpack_from('<ffI', buf, o); o += 12
        q = np.frombuffer(zlib.decompress(buf[o:o + ln]), np.uint8).reshape(shape); o += ln
        feats.append((q.astype(np.float32) / 255 * (hi - lo) + lo).astype(np.float32))
    return feats
