"""Dataset preparation + in-memory training dataset for 2D binary segmentation.

`prepare()` reads the raw dataset once, resizes everything to SIZE x SIZE and stores
  cache/<ds>_<size>.npz  : imgs uint8 [N,H,W,3], masks uint8 [N,H,W] (0/1), ids
  splits/<ds>.json       : fixed train/val/test id lists (committed, so every machine uses the same split)
A small test-only npz (cache/<ds>_<size>_test.npz) is what gets copied to edge devices.

Split rules (leak-free):
  kvasir   : Kvasir-SEG only (kvasir-sessile is a duplicate subset), random 80/10/10, seed 42
  cvc      : CVC-ClinicDB split by *video sequence* (metadata.csv sequence_id), ~80/10/10 of frames
  isic2018 : Task1 training set (2594 with GT), random 70/10/20, seed 42
"""
import argparse
import csv
import json
import os
import random
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, 'data')
CACHE = os.path.join(ROOT, 'cache')
SPLITS = os.path.join(ROOT, 'splits')
DATASETS = ('kvasir', 'cvc', 'isic2018')


def _pairs(ds):
    """Return list of (id, img_path, mask_path, group). group is used for grouped splits."""
    out = []
    if ds == 'kvasir':
        d = os.path.join(DATA, 'kvasir', 'kvasir-seg')
        for f in sorted(os.listdir(os.path.join(d, 'images'))):
            if f.lower().endswith('.jpg'):
                out.append((f[:-4], os.path.join(d, 'images', f), os.path.join(d, 'masks', f), f[:-4]))
    elif ds == 'cvc':
        d = os.path.join(DATA, 'cvc')
        with open(os.path.join(d, 'metadata.csv')) as fh:
            for r in csv.DictReader(fh):
                out.append((r['frame_id'], os.path.join(d, r['png_image_path']),
                            os.path.join(d, r['png_mask_path']), r['sequence_id']))
        out.sort(key=lambda x: int(x[0]))
    elif ds == 'isic2018':
        d = os.path.join(DATA, 'isic2018')
        im_dir = os.path.join(d, 'ISIC2018_Task1-2_Training_Input')
        gt_dir = os.path.join(d, 'ISIC2018_Task1_Training_GroundTruth')
        for f in sorted(os.listdir(im_dir)):
            if f.endswith('.jpg'):
                i = f[:-4]
                out.append((i, os.path.join(im_dir, f), os.path.join(gt_dir, i + '_segmentation.png'), i))
    else:
        raise ValueError(ds)
    return out


def _make_split(ds, pairs, seed=42):
    ratios = {'kvasir': (0.8, 0.1), 'cvc': (0.8, 0.1), 'isic2018': (0.7, 0.1)}[ds]
    rng = random.Random(seed)
    if ds == 'cvc':  # split whole sequences: fill test, then val, to >= their ratio of frames; rest -> train
        groups = {}
        for i, _, _, g in pairs:
            groups.setdefault(g, []).append(i)
        keys = sorted(groups, key=int)
        rng.shuffle(keys)
        n = len(pairs)
        split = {'train': [], 'val': [], 'test': []}
        test_ratio = 1 - ratios[0] - ratios[1]
        for k in keys:
            if len(split['test']) < test_ratio * n:
                split['test'] += groups[k]
            elif len(split['val']) < ratios[1] * n:
                split['val'] += groups[k]
            else:
                split['train'] += groups[k]
        split['groups'] = {s: sorted({g for i, _, _, g in pairs if i in set(split[s])}, key=int)
                           for s in ('train', 'val', 'test')}
        return split
    ids = [p[0] for p in pairs]
    rng.shuffle(ids)
    a, b = int(len(ids) * ratios[0]), int(len(ids) * (ratios[0] + ratios[1]))
    return {'train': sorted(ids[:a]), 'val': sorted(ids[a:b]), 'test': sorted(ids[b:])}


def _load(p, size):
    _, ip, mp, _ = p
    img = Image.open(ip).convert('RGB').resize((size, size), Image.BILINEAR, reducing_gap=3.0)
    m = np.asarray(Image.open(mp).convert('L'))
    m = Image.fromarray(((m > 127) * 255).astype(np.uint8)).resize((size, size), Image.NEAREST)
    return np.asarray(img), (np.asarray(m) > 127).astype(np.uint8)


def prepare(ds, size=256, workers=16):
    os.makedirs(CACHE, exist_ok=True)
    os.makedirs(SPLITS, exist_ok=True)
    pairs = _pairs(ds)
    split_path = os.path.join(SPLITS, f'{ds}.json')
    if os.path.exists(split_path):
        split = json.load(open(split_path))
    else:
        split = _make_split(ds, pairs)
        json.dump(split, open(split_path, 'w'), indent=1)
    with ThreadPoolExecutor(workers) as ex:
        res = list(ex.map(lambda p: _load(p, size), pairs))
    imgs = np.stack([r[0] for r in res])
    masks = np.stack([r[1] for r in res])
    ids = np.array([p[0] for p in pairs])
    out = os.path.join(CACHE, f'{ds}_{size}.npz')
    np.savez(out, imgs=imgs, masks=masks, ids=ids)
    test = np.isin(ids, split['test'])
    np.savez_compressed(os.path.join(CACHE, f'{ds}_{size}_test.npz'),
                        imgs=imgs[test], masks=masks[test], ids=ids[test])
    print(f'{ds}: {len(ids)} images -> {out}  '
          f'train/val/test = {len(split["train"])}/{len(split["val"])}/{len(split["test"])}')


def load_split(ds, split, size=256):
    """Return (imgs uint8 NHWC, masks uint8 NHW, ids) for one split."""
    z = np.load(os.path.join(CACHE, f'{ds}_{size}.npz'))
    sp = json.load(open(os.path.join(SPLITS, f'{ds}.json')))
    sel = np.isin(z['ids'], sp[split])
    return z['imgs'][sel], z['masks'][sel], z['ids'][sel]


try:
    import torch
    from torch.utils.data import Dataset

    class SegDataset(Dataset):
        """In-memory dataset. Returns float image in [0,1] (normalisation lives inside the model)."""

        def __init__(self, ds, split, size=256, augment=False):
            self.imgs, self.masks, self.ids = load_split(ds, split, size)
            self.augment = augment

        def __len__(self):
            return len(self.imgs)

        def __getitem__(self, i):
            img = self.imgs[i].astype(np.float32) / 255.0
            m = self.masks[i].astype(np.float32)
            if self.augment:
                if random.random() < 0.5:
                    img, m = img[:, ::-1], m[:, ::-1]
                if random.random() < 0.5:
                    img, m = img[::-1], m[::-1]
                k = random.randint(0, 3)
                img, m = np.rot90(img, k), np.rot90(m, k)
                if random.random() < 0.8:  # brightness / contrast jitter
                    a = random.uniform(0.8, 1.2)
                    b = random.uniform(-0.1, 0.1)
                    img = np.clip(img * a + b, 0, 1)
            img = torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1)))
            m = torch.from_numpy(np.ascontiguousarray(m))[None]
            return img, m
except ImportError:  # edge devices: numpy-only usage of load_split / prepare
    pass


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('datasets', nargs='*', default=list(DATASETS))
    ap.add_argument('--size', type=int, default=256)
    a = ap.parse_args()
    for d in a.datasets:
        prepare(d, a.size)
