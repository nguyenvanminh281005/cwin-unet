"""Train one model on one dataset with a single, shared recipe (same for every baseline).

  python -m edgeseg.train --model unext --dataset kvasir
Outputs runs/<dataset>/<model>/{best.pt, log.csv, result.json}
"""
import argparse
import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.flop_counter import FlopCounterMode

from .data import SegDataset
from edge.metrics import SegMeter
from .models import build_model

AUX_W = [0.1, 0.2, 0.3, 0.4, 0.5]  # deep-supervision weights (EGE-UNet recipe)


def seg_loss(logits, target):
    bce = F.binary_cross_entropy_with_logits(logits, target)
    p = torch.sigmoid(logits).flatten(1)
    t = target.flatten(1)
    dice = 1 - (2 * (p * t).sum(1) + 1) / (p.sum(1) + t.sum(1) + 1)
    return bce + dice.mean()


def total_loss(out, target):
    if isinstance(out, tuple):
        main, aux = out
        return seg_loss(main, target) + sum(w * seg_loss(a, target) for w, a in zip(AUX_W, aux))
    return seg_loss(out, target)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    meter = SegMeter()
    for x, y in loader:
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=device.type == 'cuda'):
            out = model(x.to(device, non_blocking=True))
        meter.update((out.float() > 0).squeeze(1).cpu().numpy(), y.squeeze(1).numpy() > 0.5)
    return meter.result()


def complexity(model, size):
    model = model.eval().cpu()
    with FlopCounterMode(display=False) as fc:
        model(torch.rand(1, 3, size, size))
    return {'params_M': sum(p.numel() for p in model.parameters()) / 1e6,
            'gmacs': fc.get_total_flops() / 2e9}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--dataset', required=True)
    ap.add_argument('--size', type=int, default=256)
    ap.add_argument('--epochs', type=int, default=200)
    ap.add_argument('--bs', type=int, default=16)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--wd', type=float, default=1e-4)
    ap.add_argument('--warmup', type=int, default=5)
    ap.add_argument('--eval_every', type=int, default=5)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--out', default='runs')
    a = ap.parse_args()

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    out_dir = os.path.join(a.out, a.dataset, a.model + ('' if a.seed == 0 else f'_s{a.seed}'))
    os.makedirs(out_dir, exist_ok=True)

    tr = DataLoader(SegDataset(a.dataset, 'train', a.size, augment=True), a.bs, shuffle=True,
                    num_workers=a.workers, pin_memory=True, drop_last=True, persistent_workers=True)
    va = DataLoader(SegDataset(a.dataset, 'val', a.size), 32, num_workers=2)
    te = DataLoader(SegDataset(a.dataset, 'test', a.size), 32, num_workers=2)

    model = build_model(a.model, a.size)
    cx = complexity(model, a.size)
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    total = a.epochs * len(tr)
    warm = a.warmup * len(tr)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / (total - warm))))

    best, best_ep, t0 = -1, -1, time.time()
    log = open(os.path.join(out_dir, 'log.csv'), 'w')
    log.write('epoch,loss,val_dice,val_iou,time_s\n')
    for ep in range(1, a.epochs + 1):
        model.train()
        losses = []
        for x, y in tr:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                out = model(x)
            out = tuple((o.float() if not isinstance(o, list) else [i.float() for i in o]) for o in out) \
                if isinstance(out, tuple) else out.float()
            loss = total_loss(out, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step(); sched.step()
            losses.append(loss.item())
        if ep % a.eval_every == 0 or ep == a.epochs:
            v = evaluate(model, va, device)
            log.write(f'{ep},{np.mean(losses):.4f},{v["dice"]:.4f},{v["iou"]:.4f},{time.time() - t0:.0f}\n'); log.flush()
            if v['dice'] > best:
                best, best_ep = v['dice'], ep
                torch.save({'model': a.model, 'size': a.size, 'state_dict': model.state_dict()},
                           os.path.join(out_dir, 'best.pt'))
            print(f'[{a.dataset}/{a.model}] ep {ep} loss {np.mean(losses):.4f} val dice {v["dice"]:.4f} '
                  f'(best {best:.4f}@{best_ep}) {time.time() - t0:.0f}s', flush=True)

    model.load_state_dict(torch.load(os.path.join(out_dir, 'best.pt'))['state_dict'])
    res = {'model': a.model, 'dataset': a.dataset, 'size': a.size, 'seed': a.seed, 'best_epoch': best_ep,
           'val': evaluate(model, va, device), 'test': evaluate(model, te, device), **cx,
           'train_time_s': round(time.time() - t0), 'args': vars(a)}
    json.dump(res, open(os.path.join(out_dir, 'result.json'), 'w'), indent=1)
    print('RESULT', json.dumps({k: res[k] for k in ('model', 'dataset', 'test', 'params_M', 'gmacs')}))


if __name__ == '__main__':
    main()
