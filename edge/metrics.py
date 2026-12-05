"""numpy-only metrics (also used on edge devices, where torch is not installed).

Reported numbers follow the polyp/skin-lesion literature: mean over images of per-image Dice/IoU
(an image where both prediction and GT are empty counts as 1). Global (pooled-pixel) Dice is
reported too, but it is NOT what most papers report.
"""
import numpy as np


class SegMeter:
    def __init__(self):
        self.dice, self.iou = [], []
        self.tp = self.fp = self.fn = 0

    def update(self, pred, gt):
        """pred, gt: bool/0-1 arrays of shape (N,H,W)."""
        pred = pred.astype(bool).reshape(len(pred), -1)
        gt = gt.astype(bool).reshape(len(gt), -1)
        tp = (pred & gt).sum(1).astype(np.float64)
        fp = (pred & ~gt).sum(1).astype(np.float64)
        fn = (~pred & gt).sum(1).astype(np.float64)
        empty = (tp + fp + fn) == 0
        self.dice += list(np.where(empty, 1.0, 2 * tp / np.maximum(2 * tp + fp + fn, 1)))
        self.iou += list(np.where(empty, 1.0, tp / np.maximum(tp + fp + fn, 1)))
        self.tp += tp.sum(); self.fp += fp.sum(); self.fn += fn.sum()

    def result(self):
        return {'dice': float(np.mean(self.dice)), 'iou': float(np.mean(self.iou)),
                'dice_global': float(2 * self.tp / max(2 * self.tp + self.fp + self.fn, 1)),
                'n': len(self.dice)}
