"""Aggregate everything into results/REPORT.md (+ Pareto plots).

    python -m edgeseg.report
Sources: runs/*/*/result.json, nnunet_data/results_*.json, deploy/*/*/deploy.json,
         results/bench_*.jsonl, results/accuracy_*.jsonl, results/offload_*.jsonl
"""
import glob
import json
import os
from collections import defaultdict

VARIANT = {'model_fp32.onnx': 'ort-fp32', 'model_int8.onnx': 'ort-int8', 'ov_fp32.xml': 'ov-fp32',
           'ov_fp16.xml': 'ov-fp16', 'ov_int8.xml': 'ov-int8', 'tfl_fp32.tflite': 'tfl-fp32',
           'tfl_int8.tflite': 'tfl-int8'}


def jl(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def parse_model_path(p):
    parts = os.path.normpath(p).split(os.sep)
    return parts[-3], parts[-2], VARIANT.get(parts[-1], parts[-1])  # dataset, model, variant


def main():
    os.makedirs('results', exist_ok=True)
    out = ['# Results\n']

    # 1. training accuracy
    runs = [json.load(open(f)) for f in sorted(glob.glob('runs/*/*/result.json'))]
    runs += [{'model': 'nnunet_2d', 'dataset': r['dataset'], 'test': r['test'], 'params_M': None, 'gmacs': None}
             for r in (json.load(open(f)) for f in glob.glob('nnunet_data/results_*.json'))]
    dsets = sorted({r['dataset'] for r in runs})
    models = sorted({r['model'] for r in runs}, key=lambda m: next((-(r['gmacs'] or 1e9) for r in runs if r['model'] == m), 0))
    acc = {(r['dataset'], r['model']): r for r in runs}
    out.append('## 1. Accuracy (PyTorch, test split, mean per-image Dice)\n')
    out.append('| model | params (M) | GMACs @256 | ' + ' | '.join(dsets) + ' |')
    out.append('|---|---|---|' + '---|' * len(dsets))
    for m in models:
        r0 = next(r for r in runs if r['model'] == m)
        cells = [f"{acc[(d, m)]['test']['dice']:.4f}" if (d, m) in acc else '' for d in dsets]
        p = f"{r0['params_M']:.3f}" if r0.get('params_M') else '-'
        g = f"{r0['gmacs']:.3f}" if r0.get('gmacs') else '-'
        out.append(f'| {m} | {p} | {g} | ' + ' | '.join(cells) + ' |')

    # 2. quantisation / export accuracy
    dep = {}
    for f in glob.glob('deploy/*/*/deploy.json'):
        j = json.load(open(f))
        for v, r in j.get('eval', {}).items():
            dep[(j['dataset'], j['model'], VARIANT.get(v, v))] = r['dice']
    for f in glob.glob('results/accuracy_*.jsonl'):
        dev = os.path.basename(f)[9:-6]
        for r in jl(f):
            d, m, v = parse_model_path(r['model'])
            dep[(d, m, f'{v}@{dev}')] = r['dice']
    if dep:
        variants = sorted({k[2] for k in dep})
        out.append('\n## 2. Dice after export / quantisation (test split, batch 1)\n')
        out.append('| dataset | model | ' + ' | '.join(variants) + ' |')
        out.append('|---|---|' + '---|' * len(variants))
        for d, m in sorted({k[:2] for k in dep}):
            out.append(f'| {d} | {m} | ' + ' | '.join(
                f'{dep[(d, m, v)]:.4f}' if (d, m, v) in dep else '' for v in variants) + ' |')

    # 3. latency per device
    bench = defaultdict(dict)
    for f in glob.glob('results/bench_*.jsonl'):
        for r in jl(f):
            if 'error' in r or 'p50_ms' not in r:
                continue
            d, m, v = parse_model_path(r['model'])
            bench[r['sysinfo']['device']][(d, m, v, r['threads'])] = r
    pareto_pts = defaultdict(list)
    for dev, rows in sorted(bench.items()):
        si = next(iter(rows.values()))['sysinfo']
        out.append(f"\n## 3. Latency on `{dev}` ({si.get('cpu')}, {si.get('cores')} cores) - p50 ms, batch 1\n")
        thr = sorted({k[3] for k in rows})
        vs = sorted({k[2] for k in rows})
        out.append('| dataset | model | ' + ' | '.join(f'{v} t{t}' for v in vs for t in thr) + ' |')
        out.append('|---|---|' + '---|' * (len(vs) * len(thr)))
        for d, m in sorted({k[:2] for k in rows}):
            out.append(f'| {d} | {m} | ' + ' | '.join(
                f"{rows[(d, m, v, t)]['p50_ms']:.1f}" if (d, m, v, t) in rows else '' for v in vs for t in thr) + ' |')
            for v in vs:
                for t in thr:
                    key = (d, m, v.split('@')[0])
                    if (d, m, v, t) in rows and key in dep:
                        pareto_pts[(dev, d, t)].append((rows[(d, m, v, t)]['p50_ms'], dep[key], f'{m}/{v}'))

    # 4. offloading
    offl = [r for f in glob.glob('results/offload_*.jsonl') for r in jl(f)]
    if offl:
        nets = list(offl[0]['projected_e2e_ms'])
        out.append('\n## 4. Offloading (measured components, projected end-to-end ms)\n')
        out.append('| device | deploy | mode | dice | up kB | device ms | server ms | ' + ' | '.join(nets) + ' |')
        out.append('|---|---|---|---|---|---|---|' + '---|' * len(nets))
        for r in offl:
            out.append(f"| {r['device']} | {r['deploy']} | {r['mode']} | {r['dice']:.4f} | {r['up_bytes'] / 1e3:.1f} | "
                       f"{r['device_ms']:.1f} | {r['server_ms']:.1f} | " +
                       ' | '.join(f"{r['projected_e2e_ms'][n]:.0f}" for n in nets) + ' |')

    # Pareto plots
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        for (dev, d, t), pts in pareto_pts.items():
            fig, ax = plt.subplots(figsize=(7, 5))
            for x, y, lab in pts:
                ax.scatter(x, y, s=18)
                ax.annotate(lab, (x, y), fontsize=6)
            front, best = [], -1
            for x, y, _ in sorted(pts):
                if y > best:
                    front.append((x, y)); best = y
            ax.plot(*zip(*front), 'k--', lw=0.8, label='Pareto front')
            ax.set_xscale('log'); ax.set_xlabel('latency p50 (ms, log)'); ax.set_ylabel('test Dice')
            ax.set_title(f'{d} on {dev}, {t} threads'); ax.legend()
            p = f'results/pareto_{dev}_{d}_t{t}.png'
            fig.tight_layout(); fig.savefig(p, dpi=150); plt.close(fig)
            out.append(f'\n![{p}]({os.path.basename(p)})')
    except ImportError:
        pass

    open('results/REPORT.md', 'w').write('\n'.join(out) + '\n')
    print('\n'.join(out))


if __name__ == '__main__':
    main()
