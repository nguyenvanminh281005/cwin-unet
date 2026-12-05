from __future__ import print_function, division
import os
from PIL import Image
import numpy as np
import random
from torchvision import transforms as T
from torchvision.transforms import functional as F
from torch.utils.data import Dataset
from .paths import Path
from .transform import custom_transforms as tr

def transform_baseline(args,image,GT,augmentation_prob=0.5,mode="train"):
    assert image.size==GT.size
    RotationDegrees = [0, 90, 180, 270]
    aspect_ratio = image.size[1] / image.size[0]
    Transform = []
    ResizeRange = random.randint(300, 320)
    Transform.append(T.Resize((int(ResizeRange * aspect_ratio), ResizeRange)))
    p_transform = random.random()
    if (mode == 'train') and p_transform <= augmentation_prob:
        RotationDegree = random.randint(0, 3)
        RotationDegree = RotationDegrees[RotationDegree]
        if (RotationDegree == 90) or (RotationDegree == 270):
            aspect_ratio = 1 / aspect_ratio
        Transform.append(T.RandomRotation((RotationDegree, RotationDegree)))
        RotationRange = random.randint(-10, 10)
        Transform.append(T.RandomRotation((RotationRange, RotationRange)))
        CropRange = random.randint(250, 270)
        Transform.append(T.CenterCrop((int(CropRange * aspect_ratio), CropRange)))
        Transform = T.Compose(Transform)
        image = Transform(image)
        GT = Transform(GT)
        ShiftRange_left = random.randint(0, 20)
        ShiftRange_upper = random.randint(0, 20)
        ShiftRange_right = image.size[0] - random.randint(0, 20)
        ShiftRange_lower = image.size[1] - random.randint(0, 20)
        image = image.crop(box=(ShiftRange_left, ShiftRange_upper, ShiftRange_right, ShiftRange_lower))
        GT = GT.crop(box=(ShiftRange_left, ShiftRange_upper, ShiftRange_right, ShiftRange_lower))
        if random.random() < 0.5:
            image = F.hflip(image)
            GT = F.hflip(GT)
        if random.random() < 0.5:
            image = F.vflip(image)
            GT = F.vflip(GT)
        Transform = T.ColorJitter(brightness=0.2, contrast=0.2, hue=0.02)
        image = Transform(image)
        Transform = []
    Transform.append(T.Resize((args.crop_size, args.crop_size)))
    Transform.append(T.ToTensor())
    Transform = T.Compose(Transform)
    image = Transform(image)
    GT = Transform(GT)
    Norm_ = T.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    image = Norm_(image)
    return image, GT

class ISIC2018Segmentation(Dataset):
    """
    ISIC2018 dataset
    """
    NUM_CLASSES = 2
    def __init__(self,
                 args,
                 base_dir=Path.db_root_dir('isic2018'),
                 split='train',
                 is_baseline_transform=False,
                 data_limit=None,
                 ):
        """
        :param base_dir: path to VOC dataset directory
        :param split: train/val
        :param transform: transform to apply     CXHXW   1XHXW
        :param data_limit: limit the number of data samples
        """
        super().__init__()
        self.is_baseline_transform=is_baseline_transform
        self.flag=split
        self.args = args
        self._base_dir = base_dir
        self.data_limit = data_limit

        split_alias = {
            'train': 'train',
            'valid': 'valid',
            'val': 'valid',
            'test': 'test'
        }
        split_dir_name = split_alias.get(split, split)
        split_dir = os.path.join(self._base_dir, split_dir_name)

        self._image_dir = None
        self._cat_dir = None

        self.data_list = []
        self.gt_list = []
        
        valid_pairs = []

        # Preferred layout: base_dir/{train|valid|test} containing both image and mask files.
        if os.path.isdir(split_dir):
            image_files = sorted([
                f for f in os.listdir(split_dir)
                if f.lower().endswith('.jpg')
            ])

            for filename in image_files:
                img_path = os.path.join(split_dir, filename)
                gt_filename = filename.rsplit('.jpg', 1)[0] + '_segmentation.png'
                gt_path = os.path.join(split_dir, gt_filename)
                if os.path.exists(gt_path):
                    valid_pairs.append((img_path, gt_path))

        else:
            # Backward-compatible fallback for legacy ISIC structure.
            # Splits ISIC2018_Task1-2_Training_Input into train/val/test
            # using args.train_portion (default 0.7) and args.val_portion (default 0.2).
            # test portion = 1 - train_portion - val_portion (default 0.1).
            self._image_dir = os.path.join(self._base_dir, 'ISIC2018_Task1-2_Training_Input')
            self._cat_dir = os.path.join(self._base_dir, 'ISIC2018_Task1_Training_GroundTruth')

            if not os.path.isdir(self._image_dir):
                raise FileNotFoundError(
                    f"Split directory not found: {split_dir}, and legacy image directory not found: {self._image_dir}"
                )
            if not os.path.isdir(self._cat_dir):
                raise FileNotFoundError(
                    f"Split directory not found: {split_dir}, and legacy ground truth directory not found: {self._cat_dir}"
                )

            image_files = sorted([f for f in os.listdir(self._image_dir) if f.lower().endswith('.jpg')])
            all_pairs = []
            for filename in image_files:
                img_path = os.path.join(self._image_dir, filename)
                gt_filename = filename.replace('.jpg', '_segmentation.png')
                gt_path = os.path.join(self._cat_dir, gt_filename)
                if os.path.exists(gt_path):
                    all_pairs.append((img_path, gt_path))

            # Deterministic shuffle with fixed seed for reproducible split
            rng = random.Random(42)
            indices = list(range(len(all_pairs)))
            rng.shuffle(indices)

            # Apply data_limit BEFORE splitting so total(train+val+test) = data_limit
            if self.data_limit and self.data_limit < len(indices):
                indices = indices[:self.data_limit]

            train_ratio = getattr(self.args, 'train_portion', 0.7)
            val_ratio = getattr(self.args, 'val_portion', 0.2)
            n = len(indices)
            n_train = int(n * train_ratio)
            n_val = int(n * val_ratio)
            # test gets the remainder: n - n_train - n_val

            if split_dir_name == 'train':
                selected = sorted(indices[:n_train])
            elif split_dir_name == 'valid':
                selected = sorted(indices[n_train:n_train + n_val])
            elif split_dir_name == 'test':
                selected = sorted(indices[n_train + n_val:])
            else:
                selected = indices  # fallback: use all

            valid_pairs = [all_pairs[i] for i in selected]
        
        for img_path, gt_path in valid_pairs:
            self.data_list.append(img_path)
            self.gt_list.append(gt_path)

        self.img_ids = [os.path.basename(p).split('.')[0] for p in self.data_list]

        if len(self.data_list) == 0:
             print(f"Warning: No image/mask pairs found for split '{split}'. Check dataset structure.")

        # Display stats
        print('Number of images in {}: {:d}'.format(split, len(self.data_list)))

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, index):
        _img, _target = self._make_img_gt_point_pair(index)
        # change the _target value range, the transform just change the value type
        if not self.is_baseline_transform:
            if self.flag == "train":
                image, mask = self.transform_tr(_img, _target)
                return image, mask, self.img_ids[index]
            else:
                image, mask = self.transform_val(_img, _target)
                #image, mask = self.transform_test(_img, _target)
                return image, mask, self.img_ids[index]
        else:
            if self.flag == "train":
                image, mask = self.transform_tr_baseline(_img, _target,mode="train")
                return image, mask, self.img_ids[index]
            else:
                image, mask = self.transform_tr_baseline(_img, _target,mode="valid")
                return image, mask, self.img_ids[index]


    def _make_img_gt_point_pair(self, index):
        _img = Image.open(self.data_list[index]).convert('RGB')
        _target = Image.open(self.gt_list[index])
        
        _target=(np.asarray(_target)>0).astype(np.float32)
        _target=Image.fromarray(_target)
        return _img, _target

    def transform_tr(self,img,mask):
        composed_transforms=tr.Compose([
            # tr.RandomVerticallyFlip(),
            tr.RandomHorizontalFlip(),
            # tr.RandomRotate(),
            tr.RandomScaleCrop(base_size=self.args.base_size, crop_size=self.args.crop_size),
            #tr.RandomColorJitter(),
            #tr.RandomGaussianBlur(),
            tr.Totensor_Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
        ])
        return composed_transforms(img,mask)

    def transform_val(self, img,mask):
        composed_transforms = tr.Compose([
            tr.FixScaleCrop(crop_size=self.args.crop_size),
            tr.Totensor_Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
        ])
        return composed_transforms(img,mask)

    def transform_test(self, img,mask):
        composed_transforms = tr.Compose([
            tr.FixedResize(size=(256, 256)),
            tr.Totensor_Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
        ])
        return composed_transforms(img,mask)

    def transform_tr_v2(self,img,mask):
        composed_transforms = tr.Compose([
            tr.FixedResize(size=(256,256)),  # h,w
            tr.Totensor_Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))])
        return composed_transforms(img,mask)

    def transform_tr_baseline(self,img,mask,mode):
        return transform_baseline(self.args,img,mask,mode=mode)

    def __str__(self):
        return 'ISIC2018(split=' + str(self.flag) + ')'

if __name__=="__main__":
    import argparse
    from torch.utils.data import DataLoader
    import torch
    parser = argparse.ArgumentParser()
    args = parser.parse_args()
    args.base_size = 256
    args.crop_size = 256
    args.dataset='isic2018'
    dataset=ISIC2018Segmentation(args,split="train",is_baseline_transform=False)
    dataloader=DataLoader(dataset,batch_size=2,num_workers=2,shuffle=True)
    count=0
    for i,sample in enumerate(dataloader):
        images,labels,_=sample
        print(torch.max(labels))
        labels = labels == torch.max(labels)
        image=images.numpy()[0].transpose(1,2,0)*255
        image=image.astype(np.uint8)
        label=labels.numpy()[0][0].astype(np.uint8)
        image=Image.fromarray(image)
        image.show("Image")
        label[label==1]=255
        label=Image.fromarray(label)
        label.show("label")
        count+=1
        if count>5:
            break