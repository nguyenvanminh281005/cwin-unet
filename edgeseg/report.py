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


# fixed categorical order (validated palette), lightest -> heaviest model; nnU-Net = neutral reference
COLORS = {'egeunet': '#257de0', 'unext': '#f47230', 'unet8': '#00b894', 'smp_mnv4s': '#f2a600',
          'smp_mbv2': '#ee7fac', 'unet16': '#008a17', 'smp_r34': '#6a4ce2', 'unet32': '#ec4647', 'nnunet_2d': '#666666'}
MARKER = {'ort': 'o', 'ov': 's', 'tfl': '^'}


def pareto_plot(dev, d, t, pts, floor=0.5):
    """pts: (latency_ms, dice, model, variant). FP = hollow, INT8 = filled; marker = runtime.
    Points below `floor` (INT8 collapses) are listed in a note instead of squashing the axis."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    pts = [p for p in pts if p[3] != 'ov-fp16']  # identical to ov-fp32 on x86 CPUs
    ok = [p for p in pts if p[1] >= floor]
    bad = sorted([p for p in pts if p[1] < floor], key=lambda p: p[1])
    front, best = [], -1
    for p in sorted(ok):
        if p[1] > best:
            front.append(p); best = p[1]
    fig, ax = plt.subplots(figsize=(8, 5.2))
    ax.step([p[0] for p in front], [p[1] for p in front], where='post', color='#191919', lw=1, ls='--', zorder=1)
    for x, y, m, v in ok:
        c = COLORS.get(m, '#999999'); int8 = v.endswith('int8')
        ax.scatter(x, y, s=46, marker=MARKER[v.split('-')[0]], facecolors=c if int8 else 'white',
                   edgecolors=c, linewidths=1.6, zorder=3)
    for i, (x, y, m, v) in enumerate(front):  # alternate above/below: front points share nearly equal Dice
        ax.annotate(f'{m} · {v}', (x, y), xytext=(6, 7 if i % 2 else -13), textcoords='offset points', fontsize=7.5, color='#191919')
    if bad:
        ax.text(0.99, 0.02, 'INT8 collapses (Dice < %.1f, not shown):\n' % floor +
                '\n'.join(f'{m} · {v}: {y:.2f}' for _, y, m, v in bad),
                transform=ax.transAxes, ha='right', va='bottom', fontsize=7.5, color='#666666')
    ax.set_xscale('log')
    ax.set_ylim(top=max(p[1] for p in ok) + 0.012)
    ax.set_xlabel('latency p50, batch 1 (ms, log scale)', color='#666666')
    ax.set_ylabel('test Dice (mean per image)', color='#666666')
    ax.set_title(f'{d} on {dev}, {t} thread(s)', loc='left', fontsize=11, color='#191919')
    ax.grid(True, which='major', color='#e6e6e6', lw=0.6); ax.set_axisbelow(True)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    for sp in ('left', 'bottom'):
        ax.spines[sp].set_color('#bbbbbb')
    ax.tick_params(colors='#666666', labelsize=8)
    models = [m for m in COLORS if any(p[2] == m for p in pts)]
    h1 = [Line2D([], [], marker='o', ls='', color=COLORS[m], markersize=7, label=m) for m in models]
    h2 = [Line2D([], [], marker=MARKER[r], ls='', mfc='white', mec='#191919', markersize=7, label=n)
          for r, n in (('ort', 'ONNX Runtime'), ('ov', 'OpenVINO'), ('tfl', 'LiteRT'))]
    h2 += [Line2D([], [], marker='o', ls='', mfc='white', mec='#191919', markersize=7, label='FP32/FP16 (hollow)'),
           Line2D([], [], marker='o', ls='', mfc='#191919', mec='#191919', markersize=7, label='INT8 (filled)'),
           Line2D([], [], color='#191919', ls='--', lw=1, label='Pareto front')]
    l1 = ax.legend(handles=h1, title='model', fontsize=7.5, title_fontsize=8, frameon=False,
                   loc='upper left', bbox_to_anchor=(1.01, 1))
    ax.add_artist(l1)
    ax.legend(handles=h2, title='runtime / precision', fontsize=7.5, title_fontsize=8, frameon=False,
              loc='lower left', bbox_to_anchor=(1.01, 0))
    path = f'results/pareto_{dev}_{d}_t{t}.png'
    fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)
    return os.path.basename(path)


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
            dep.setdefault((d, m, v), r['dice'])  # e.g. TFLite, evaluated only outside deploy.py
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
                        pareto_pts[(dev, d, t)].append((rows[(d, m, v, t)]['p50_ms'], dep[key], m, v))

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
        for (dev, d, t), pts in sorted(pareto_pts.items()):
            out.append(f'\n![{dev} {d} t{t}]({pareto_plot(dev, d, t, pts)})')
    except ImportError:
        pass

    open('results/REPORT.md', 'w').write('\n'.join(out) + '\n')
    print('\n'.join(out))


if __name__ == '__main__':
    main()
