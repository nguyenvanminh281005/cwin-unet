from __future__ import print_function, division
import os
import random
from PIL import Image
import numpy as np
from torch.utils.data import Dataset
from .paths import Path
from .transform import custom_transforms as tr
import tifffile as tiff

class KvasirSegmentation(Dataset):
    """
    Kvasir dataset
    """
    def __init__(self,
                 args,
                 base_dir=Path.db_root_dir('kvasir'),
                 split='train',
                 data_limit=None,
                 ):
        """
        :param base_dir: path to Kvasir dataset directory
        :param split: train/valid/test
        :param data_limit: limit the number of data samples
        """
        super(KvasirSegmentation, self).__init__()
        self.flag=split
        self.args = args
        self._base_dir = base_dir
        self.data_limit = data_limit
        
        # kvasir dataset structure
        # kvasir-sessile (196 imgs) is a subset of kvasir-seg -> using both leaks test images into train
        self.sub_dirs = ['kvasir-seg']
        
        all_items = []
        for sub_dir in self.sub_dirs:
            img_dir = os.path.join(self._base_dir, sub_dir, 'images')
            gt_dir = os.path.join(self._base_dir, sub_dir, 'masks')
            
            if os.path.exists(img_dir) and os.path.exists(gt_dir):
                filenames = os.listdir(img_dir)
                for filename in filenames:
                    # Ignore non-image files if any
                    if not filename.lower().endswith(('.png', '.jpg', '.jpeg', '.tif', '.tiff')):
                        continue
                        
                    img_path = os.path.join(img_dir, filename)
                    gt_path = os.path.join(gt_dir, filename)
                    # For masks, the filename might be slightly different or same, assume same based on instructions
                    if os.path.exists(img_path) and os.path.exists(gt_path):
                        index_name = f"{sub_dir}_{filename.split('.')[0]}"
                        all_items.append((img_path, gt_path, index_name))

        # Use a reproducible random shuffle
        split_seed = int(getattr(self.args, 'split_seed', 42))
        rng = random.Random(split_seed)
        rng.shuffle(all_items)

        total_images = len(all_items)
        train_portion = float(getattr(self.args, 'train_portion', 0.8))
        val_portion = float(getattr(self.args, 'val_portion', 0.1))

        if train_portion <= 0 or val_portion < 0 or train_portion + val_portion > 1:
            raise ValueError(
                "Invalid split ratios: train_portion={} val_portion={}. "
                "Require train_portion > 0, val_portion >= 0, and sum <= 1.".format(
                    train_portion, val_portion
                )
            )

        train_end = int(total_images * train_portion)
        val_end = train_end + int(total_images * val_portion)

        if split == 'train':
            selected_items = all_items[:train_end]
        elif split in ('valid', 'val'):
            selected_items = all_items[train_end:val_end]
        elif split == 'test':
            selected_items = all_items[val_end:]
        else:
            raise ValueError("Unsupported split '{}'. Use train/valid/test".format(split))

        if self.data_limit:
            selected_items = selected_items[:self.data_limit]
            
        self.data_list = []
        self.gt_list = []
        self.img_ids = []
        
        for img_path, gt_path, index_name in selected_items:
            self.data_list.append(img_path)
            self.gt_list.append(gt_path)
            self.img_ids.append(index_name)
        
        assert (len(self.data_list) == len(self.gt_list)), "Mismatch between images and ground truth"
        print('Number of images in {}: {:d}'.format(split, len(self.data_list)))

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, index):
        _img, _target = self._make_img_gt_point_pair(index)
        index_name = self.img_ids[index]
        if self.flag == "train":
            image, mask = self.transform_tr(_img, _target)
            return image, mask, index_name
        else:
            image, mask = self.transform_val(_img, _target)
            return image, mask, index_name

    def _make_img_gt_point_pair(self, index):
        img_path = self.data_list[index]
        if img_path.endswith('.tif'):
            _img = tiff.imread(img_path)
            _img = Image.fromarray(_img).convert("RGB")
        else:
            _img = Image.open(img_path).convert("RGB")
        
        _target = Image.open(self.gt_list[index])
        
        if _target.mode != 'L':
            _target = _target.convert('L')
        
        _target = (np.asarray(_target) / 255).astype(np.float32)
        _target = Image.fromarray(_target)
        
        return _img, _target

    def transform_tr(self, img, mask):
        crop_size = getattr(self.args, 'crop_size', 256)
        composed_transforms = tr.Compose([
            tr.PadToSquare(),
            tr.RandomHorizontalFlip(),
            tr.RandomRotate(),
            tr.FixedResize(size=(crop_size, crop_size)),
            tr.RandomColorJitter(),
            tr.RandomGaussianBlur(),
            tr.Totensor_Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
        ])
        image, mask = composed_transforms(img, mask)
        return image, mask

    def transform_val(self, img, mask):
        crop_size = getattr(self.args, 'crop_size', 256)
        composed_transforms = tr.Compose([
            tr.PadToSquare(),
            tr.FixedResize(size=(crop_size, crop_size)),
            tr.Totensor_Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
        ])
        image, mask = composed_transforms(img, mask)
        return image, mask

    def transform_test(self, img, mask):
        crop_size = getattr(self.args, 'crop_size', 256)
        composed_transforms = tr.Compose([
            tr.PadToSquare(),
            tr.FixedResize(size=(crop_size, crop_size)),
            tr.Totensor_Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
        ])
        return composed_transforms(img, mask)

    def __str__(self):
        return 'Kvasir(split=' + str(self.flag) + ')'
