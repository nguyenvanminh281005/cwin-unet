"""Latency / memory / thermal benchmark for deployed models. numpy + runtime only.

    python -m edge.bench --models deploy/kvasir/*/model*.onnx --threads 1 4 --device-name pi5
    python -m edge.bench --models m.onnx --sustain 120          # thermal-throttling run (Pi, phones)

Each (model, threads) result is appended as one JSON line to results/bench_<device>.jsonl.
Protocol: batch 1, fixed input, `warmup` untimed runs, then `runs` timed runs; model-only latency
plus pre/post-processing measured separately (uint8 HWC -> NCHW float, logits -> mask).
"""
import argparse
import glob
import json
import os
import platform
import resource
import socket
import statistics
import time

import numpy as np

from edge.runtimes import load, preprocess, postprocess


def _read(path):
    try:
        return open(path).read().strip()
    except OSError:
        return None


def cpu_temp():
    temps = [_read(p) for p in glob.glob('/sys/class/thermal/thermal_zone*/temp')]
    temps = [int(t) / 1000 for t in temps if t and t.lstrip('-').isdigit()]
    return max(temps) if temps else None


def rss_mb():
    """Current RSS from /proc (Linux/Android); falls back to peak RSS elsewhere."""
    s = _read('/proc/self/statm')
    if s:
        return int(s.split()[1]) * os.sysconf('SC_PAGE_SIZE') / 2 ** 20
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 2 ** 20 if platform.system() == 'Darwin' else r / 1024


def system_info(name):
    cpu = None
    info = _read('/proc/cpuinfo') or ''
    for key in ('model name', 'Hardware', 'Model'):
        for line in info.splitlines():
            if line.startswith(key):
                cpu = line.split(':', 1)[1].strip()
                break
        if cpu:
            break
    mem = _read('/proc/meminfo')
    return {'device': name, 'host': socket.gethostname(), 'machine': platform.machine(),
            'system': platform.platform(), 'cpu': cpu or platform.processor(), 'cores': os.cpu_count(),
            'mem_total_gb': round(int(mem.split()[1]) / 2 ** 20, 2) if mem else None,
            'governor': _read('/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor')}


def stats(ts):
    ts = sorted(ts)
    q = lambda p: ts[min(len(ts) - 1, int(p * len(ts)))]
    return {'mean_ms': statistics.fmean(ts), 'std_ms': statistics.pstdev(ts), 'p50_ms': q(.5),
            'p90_ms': q(.9), 'p99_ms': q(.99), 'min_ms': ts[0], 'fps': 1000 / statistics.fmean(ts)}


def bench_one(path, threads, size, runs, warmup, sustain, ov_device):
    rss0 = rss_mb()
    t = time.perf_counter()
    run, rt = load(path, threads, ov_device)
    load_ms = (time.perf_counter() - t) * 1e3
    img = (np.random.default_rng(0).random((size, size, 3)) * 255).astype(np.uint8)
    x = preprocess(img)
    temp0 = cpu_temp()
    for _ in range(warmup):
        y = run(x)
    ts = []
    for _ in range(runs):
        t = time.perf_counter(); y = run(x); ts.append((time.perf_counter() - t) * 1e3)
    t = time.perf_counter()
    for _ in range(20):
        postprocess(run(preprocess(img)))
    e2e = (time.perf_counter() - t) * 1e3 / 20
    res = {'model': path, 'model_mb': os.path.getsize(path) / 2 ** 20 +
           (os.path.getsize(path[:-4] + '.bin') / 2 ** 20 if path.endswith('.xml') else 0),
           'runtime': rt, 'threads': threads, 'size': size, 'runs': runs, 'load_ms': load_ms,
           **stats(ts), 'e2e_ms': e2e, 'rss_mb': rss_mb() - rss0, 'temp_start_c': temp0, 'temp_end_c': cpu_temp()}
    if sustain:  # latency over time under continuous load -> exposes thermal throttling
        trace, t_end = [], time.time() + sustain
        while time.time() < t_end:
            t = time.perf_counter(); run(x); dt = (time.perf_counter() - t) * 1e3
            trace.append((round(time.time() - (t_end - sustain), 2), round(dt, 2)))
        n = max(1, len(trace) // 10)
        res['sustain'] = {'seconds': sustain, 'first10pct_ms': statistics.fmean(d for _, d in trace[:n]),
                          'last10pct_ms': statistics.fmean(d for _, d in trace[-n:]),
                          'temp_after_c': cpu_temp(), 'trace': trace[::max(1, len(trace) // 300)]}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', nargs='+', required=True)
    ap.add_argument('--threads', type=int, nargs='+', default=[1, os.cpu_count()])
    ap.add_argument('--size', type=int, default=256)
    ap.add_argument('--runs', type=int, default=100)
    ap.add_argument('--warmup', type=int, default=20)
    ap.add_argument('--sustain', type=int, default=0, help='seconds of continuous inference (thermal test)')
    ap.add_argument('--ov-device', default='CPU')
    ap.add_argument('--device-name', default=socket.gethostname())
    ap.add_argument('--out', default='results')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    out = os.path.join(a.out, f'bench_{a.device_name}.jsonl')
    sysinfo = system_info(a.device_name)
    print(json.dumps(sysinfo))
    for m in a.models:
        for th in a.threads:
            try:
                r = bench_one(m, th, a.size, a.runs, a.warmup, a.sustain, a.ov_device)
            except Exception as e:  # keep going: one unsupported model must not kill a device session
                r = {'model': m, 'threads': th, 'error': repr(e)[:300]}
            r.update(sysinfo=sysinfo, timestamp=time.strftime('%Y-%m-%dT%H:%M:%S'))
            with open(out, 'a') as f:
                f.write(json.dumps(r) + '\n')
            short = {k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()
                     if k in ('model', 'runtime', 'threads', 'p50_ms', 'p90_ms', 'e2e_ms', 'rss_mb', 'error')}
            print(json.dumps(short), flush=True)
    print('->', out)


if __name__ == '__main__':
    main()
