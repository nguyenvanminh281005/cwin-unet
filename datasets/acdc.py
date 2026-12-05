from __future__ import print_function, division
import os
import re
import random
import h5py
import numpy as np
from PIL import Image
from torch.utils.data import Dataset
from .paths import Path
from .transform import custom_transforms as tr

class ACDCSegmentation(Dataset):
    """
    ACDC (Automated Cardiac Diagnosis Challenge) dataset.

    Folder structure:
        ACDC/
        ├── ACDC_training_slices/    (2D slices, .h5 with keys: image, label, scribble)
        ├── ACDC_training_volumes/   (3D volumes, .h5 with keys: image, label, scribble)
        └── ACDC_testing_volumes/    (3D volumes, .h5 with keys: image, label)

    Labels: 0=background, 1=RV, 2=Myo, 3=LV
    Images: float32 normalized to [0, 1], single-channel (grayscale).
    """

    NUM_CLASSES = 4  # background + 3 structures

    def __init__(
        self,
        args,
        base_dir=Path.db_root_dir('acdc'),
        split='train',
        data_limit=None,
    ):
        """
        :param args: experiment arguments
        :param base_dir: path to ACDC dataset root
        :param split: 'train' | 'valid' | 'test'
        :param data_limit: optional cap on the number of samples
        """
        super(ACDCSegmentation, self).__init__()
        self.flag = split
        self.args = args
        self._base_dir = base_dir
        self.data_limit = data_limit

        if split == 'train':
            # Use 2D pre-extracted slices for training
            self._data_dir = os.path.join(self._base_dir, 'ACDC_training_slices')
        elif split == 'valid':
            # Use volume files for validation (iterate over slices inside)
            self._data_dir = os.path.join(self._base_dir, 'ACDC_training_volumes')
        elif split == 'test':
            self._data_dir = os.path.join(self._base_dir, 'ACDC_testing_volumes')
        else:
            raise ValueError(f"Unknown split: {split}")

        if not os.path.exists(self._data_dir):
            raise ValueError(f"Data directory not found: {self._data_dir}")

        if split == 'train':
            self._init_slices()
        else:
            self._init_volumes()

        print(f'Number of samples in {split}: {len(self.data_list)}')

    # ------------------------------------------------------------------
    #  Initialisation helpers
    # ------------------------------------------------------------------
    def _init_slices(self):
        """Load training slices (each .h5 is one 2D image/label pair)."""
        all_files = sorted([
            f for f in os.listdir(self._data_dir)
            if f.endswith('.h5') and '(' not in f  # skip duplicates like (1)
        ])

        if self.data_limit:
            all_files = all_files[:self.data_limit]

        self.data_list = []
        self.img_ids = []
        for fname in all_files:
            self.data_list.append(os.path.join(self._data_dir, fname))
            self.img_ids.append(fname.replace('.h5', ''))

    def _init_volumes(self):
        """
        Expand each volume into per-slice entries so that
        __getitem__ still returns a single 2D image.
        """
        vol_files = sorted([
            f for f in os.listdir(self._data_dir) if f.endswith('.h5')
        ])

        train_ratio = float(getattr(self.args, 'train_portion', 0.8))
        val_ratio = float(getattr(self.args, 'val_portion', 0.1))
        if train_ratio < 0 or val_ratio < 0 or train_ratio + val_ratio > 1:
            raise ValueError(
                f"Invalid split ratios: train_portion={train_ratio}, val_portion={val_ratio}. "
                "Require train_portion >= 0, val_portion >= 0 and train_portion + val_portion <= 1."
            )

        indices = list(range(len(vol_files)))
        seed = int(getattr(self.args, 'manualSeed', 100))
        rng = random.Random(seed)
        rng.shuffle(indices)

        # Apply data_limit BEFORE splitting so total(train+valid+test) = data_limit
        if self.data_limit and self.data_limit < len(indices):
            indices = indices[:self.data_limit]

        n = len(indices)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)

        if self.flag == 'train':
            selected_indices = sorted(indices[:n_train])
        elif self.flag == 'valid':
            selected_indices = sorted(indices[n_train:n_train + n_val])
        elif self.flag == 'test':
            selected_indices = sorted(indices[n_train + n_val:])
        else:
            raise ValueError(f"Unknown split: {self.flag}")

        vol_files = [vol_files[i] for i in selected_indices]

        self.data_list = []  # (h5_path, slice_idx)
        self.img_ids = []
        for fname in vol_files:
            h5_path = os.path.join(self._data_dir, fname)
            with h5py.File(h5_path, 'r') as f:
                num_slices = f['image'].shape[0]
            for s in range(num_slices):
                self.data_list.append((h5_path, s))
                self.img_ids.append(f"{fname.replace('.h5', '')}_slice_{s}")

    # ------------------------------------------------------------------
    #  Dataset interface
    # ------------------------------------------------------------------
    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, index):
        _img, _target = self._make_img_gt_pair(index)
        index_name = self.img_ids[index]

        if self.flag == 'train':
            image, mask = self.transform_tr(_img, _target)
        else:
            image, mask = self.transform_val(_img, _target)

        return image, mask, index_name

    def _make_img_gt_pair(self, index):
        if self.flag == 'train':
            h5_path = self.data_list[index]
            with h5py.File(h5_path, 'r') as f:
                img = f['image'][:]        # (H, W) float32
                label = f['label'][:]      # (H, W) uint8
        else:
            h5_path, slice_idx = self.data_list[index]
            with h5py.File(h5_path, 'r') as f:
                img = f['image'][slice_idx]    # (H, W)
                label = f['label'][slice_idx]  # (H, W)

        # Convert single-channel grayscale to 3-channel RGB for consistency
        img = np.stack([img, img, img], axis=-1)  # (H, W, 3)
        # Clip to [0, 1] and convert to uint8 for PIL
        img = (np.clip(img, 0, 1) * 255).astype(np.uint8)
        _img = Image.fromarray(img, mode='RGB')

        # Binary segmentation: any cardiac structure (RV=1, Myo=2, LV=3) → foreground (1)
        # background (0) → background (0)
        _target = (label > 0).astype(np.float32)
        _target = Image.fromarray(_target)

        return _img, _target

    # ------------------------------------------------------------------
    #  Transforms
    # ------------------------------------------------------------------
    def transform_tr(self, img, mask):
        composed = tr.Compose([
            tr.RandomHorizontalFlip(),
            tr.RandomRotate(),
            tr.FixedResize(size=(256, 256)),
            tr.RandomColorJitter(),
            tr.RandomGaussianBlur(),
            tr.Totensor_Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
        ])
        return composed(img, mask)

    def transform_val(self, img, mask):
        composed = tr.Compose([
            tr.FixedResize(size=(256, 256)),
            tr.Totensor_Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
        ])
        return composed(img, mask)

    def __str__(self):
        return f'ACDC(split={self.flag})'


if __name__ == '__main__':
    import argparse
    from torch.utils.data import DataLoader
    import torch

    parser = argparse.ArgumentParser()
    args = parser.parse_args()
    args.dataset = 'acdc'

    for split in ['train', 'valid', 'test']:
        print(f'\n--- {split} ---')
        dataset = ACDCSegmentation(args, split=split)
        loader = DataLoader(dataset, batch_size=1, num_workers=0, shuffle=False)
        for i, (images, labels, name) in enumerate(loader):
            print(f'{name[0]}  img={images.shape}  lbl={labels.shape}  '
                  f'lbl_unique={torch.unique(labels).tolist()}')
            if i >= 4:
                break