from __future__ import print_function, division
import os
from PIL import Image
import numpy as np
from torch.utils.data import Dataset
from .paths import Path
from .transform import custom_transforms as tr
import cv2
import tifffile as tiff

class COVIDSegmentation(Dataset):
    """
    COVID-19 dataset
    """
    def __init__(self,
                 args,
                 base_dir=Path.db_root_dir('covid'),
                 split='train',
                 data_limit=None,
                 ):
        """
        :param base_dir: path to COVID dataset directory
        :param split: train/valid
        :param transform: transform to apply
        :param data_limit: limit the number of data samples
        """
        super(COVIDSegmentation, self).__init__()
        self.flag=split
        self.args = args
        self._base_dir = base_dir
        self.data_limit = data_limit
        
        self._image_dir = os.path.join(self._base_dir, 'frames')
        self._cat_dir = os.path.join(self._base_dir, 'masks')
        
        if not os.path.exists(self._image_dir):
            raise ValueError(f"Image directory not found: {self._image_dir}")
        if not os.path.exists(self._cat_dir):
            raise ValueError(f"Mask directory not found: {self._cat_dir}")

        self.filenames = os.listdir(self._image_dir)
        self.data_list = []
        self.gt_list = []
        self.img_ids=[]
        
        # Sort filenames
        self.filenames = sorted(self.filenames)
        
        # Split dataset into train/valid (80/20 split by default)
        total_images = len(self.filenames)
        train_size = int(total_images * 0.8)
        
        if split == 'train':
            self.filenames = self.filenames[:train_size]
        else:  # valid
            self.filenames = self.filenames[train_size:]
        
        # Apply data_limit if specified
        if self.data_limit:
            self.filenames = self.filenames[:self.data_limit]
        
        for filename in self.filenames:
            index_name = filename.split(".")[0]
            img_path = os.path.join(self._image_dir, filename)
            gt_path = os.path.join(self._cat_dir, filename)
            
            if os.path.exists(img_path) and os.path.exists(gt_path):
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
            image,mask= self.transform_tr(_img,_target)
            return image,mask,index_name
        else:
            image, mask=self.transform_val(_img,_target)
            return image,mask,index_name

    def _make_img_gt_point_pair(self, index):
        img_path = self.data_list[index]
        _img = Image.open(img_path).convert("RGB")
        
        _target = Image.open(self.gt_list[index])
        
        if _target.mode != 'L':
            _target = _target.convert('L')
        
        _target = (np.asarray(_target) / 255).astype(np.float32)
        _target = Image.fromarray(_target)
        
        return _img, _target


    def transform_tr(self,img,mask):
        composed_transforms=tr.Compose([
            tr.RandomHorizontalFlip(),
            tr.RandomRotate(),
            tr.FixedResize(size=(256,256)),
            tr.RandomColorJitter(),
            tr.RandomGaussianBlur(),
            tr.Totensor_Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
        ])
        image, mask = composed_transforms(img, mask)
        return image, mask

    def transform_val(self, img,mask):
        composed_transforms = tr.Compose([
            tr.FixedResize(size=(256, 256)),
            tr.Totensor_Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
        ])
        image, mask = composed_transforms(img, mask)
        return image, mask

    def __str__(self):
        return 'COVID(split=' + str(self.flag) + ')'