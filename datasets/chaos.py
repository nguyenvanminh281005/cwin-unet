#coding:utf-8
import os
from PIL import Image
import numpy as np
import random
from torch.utils.data import Dataset
import torchvision.transforms.functional as tf
import torch
from .paths import Path
from .transform import custom_transforms as tr
import re
import pydicom

class CHAOSegmentation(Dataset):
    """
    CHAOS dataset
    """
    def __init__(self,
                 args,
                 base_dir=Path.db_root_dir('chaos'),
                 split='train',
                 data_limit=None,
                 ):
        """
        :param base_dir: path to CHAOS dataset directory
        :param split: train/val
        :param transform: transform to apply
        :param data_limit: limit the number of data samples
        """
        super(CHAOSegmentation, self).__init__()
        self.flag = split
        self.args = args
        self.size = args.crop_size
        self._base_dir = self._resolve_ct_root(base_dir)
        self.data_limit = data_limit
        
        # base_dir already points to the CT directory from args.dataset_root
        # No need to append subdirectories
        self._image_dir = self._base_dir

        self.subdirs = os.listdir(self._image_dir)
        if args.in_channels == 1:
            self.mean = [0.2389]
            self.std = [0.2801]
        else:
            self.mean = [0.2389, 0.2389, 0.2389]
            self.std = [0.2801, 0.2801, 0.2801]
        self.all_images = []

        for subdir in self.subdirs:
            sub_images_path = os.path.join(self._image_dir, subdir, 'DICOM_anon')
            sub_masks_path = os.path.join(self._image_dir, subdir, 'Ground')
            if not os.path.isdir(sub_images_path):
                continue

            for image_name in os.listdir(sub_images_path):
                image_index_match = re.search(r'(\d+)(?!.*\d)', image_name)
                if image_index_match:
                    image_index_int = int(image_index_match.group(1))
                    image_index_str = f"{image_index_int:03d}"
                    mask_name = f"liver_GT_{image_index_str}.png"

                    img_path = os.path.join(sub_images_path, image_name)
                    mask_path = os.path.join(sub_masks_path, mask_name)

                    if os.path.isfile(img_path) and os.path.isfile(mask_path):
                        self.all_images.append((img_path, mask_path, [subdir, image_index_str]))

        assert len(self.all_images) != 0, "No images found. Check dataset paths and structure."

        split_alias = {
            'train': 'train',
            'valid': 'valid',
            'val': 'valid',
            'test': 'test'
        }
        split_name = split_alias.get(split, split)

        train_ratio = float(getattr(self.args, 'train_portion', 0.8))
        val_ratio = float(getattr(self.args, 'val_portion', 0.1))
        if train_ratio < 0 or val_ratio < 0 or train_ratio + val_ratio > 1:
            raise ValueError(
                f"Invalid split ratios: train_portion={train_ratio}, val_portion={val_ratio}. "
                "Require train_portion >= 0, val_portion >= 0 and train_portion + val_portion <= 1."
            )

        indices = list(range(len(self.all_images)))
        rng = random.Random(42)
        rng.shuffle(indices)

        # Apply data_limit BEFORE splitting so total(train+valid+test) = data_limit
        if self.data_limit and self.data_limit < len(indices):
            indices = indices[:self.data_limit]

        n = len(indices)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)

        if split_name == 'train':
            selected_indices = sorted(indices[:n_train])
        elif split_name == 'valid':
            selected_indices = sorted(indices[n_train:n_train + n_val])
        elif split_name == 'test':
            selected_indices = sorted(indices[n_train + n_val:])
        else:
            selected_indices = sorted(indices)

        self.all_images = [self.all_images[i] for i in selected_indices]
        
        print('Number of images in {}: {:d}'.format(split, len(self.all_images)))


    def __len__(self):
        return len(self.all_images)

    def __getitem__(self, index):
        image_path, mask_path, image_index = self.all_images[index]
        _img, _target = self._make_img_gt_point_pair(image_path, mask_path)

        if self.flag == "train":
            image, mask = self.transform_tr(_img, _target)
            return image, mask, image_index
        else:
            image, mask = self.transform_val(_img, _target)
            return image, mask, image_index

    def _make_img_gt_point_pair(self, img_path, target_path):
        dcm = pydicom.dcmread(img_path)
        img = Image.fromarray(dcm.pixel_array).convert('RGB' if self.args.in_channels == 3 else 'L')
        mask = Image.open(target_path).convert('L')
        return img, mask

    def transform_tr(self, img, mask):
        composed_transforms = tr.Compose([
            tr.FixedResize(size=(self.size, self.size)),
            tr.RandomVerticallyFlip(),
            tr.RandomHorizontalFlip(),
            tr.RandomElasticTransform(alpha=1.5, sigma=0.07, img_type="L")
        ])
        img, mask = composed_transforms(img, mask)
        img = tf.to_tensor(img)
        # Normalize with dataset mean and std
        img = tf.normalize(img, mean=self.mean, std=self.std)
        mask = torch.from_numpy(np.asarray(mask).astype(np.float32))
        mask[mask == 255] = 1
        return img, mask

    def transform_val(self, img, mask):
        composed_transforms = tr.Compose([
            tr.FixedResize(size=(self.size, self.size)),
        ])
        img, mask = composed_transforms(img, mask)
        img = tf.to_tensor(img)
        # Normalize with dataset mean and std
        img = tf.normalize(img, mean=self.mean, std=self.std)
        mask = torch.from_numpy(np.asarray(mask).astype(np.float32))
        mask[mask == 255] = 1
        return img, mask

    def _resolve_ct_root(self, base_dir):
        """Accept various CHAOS root layouts and return the CT patient directory."""
        candidate_roots = [
            base_dir,
            os.path.join(base_dir, 'CHAOS_Train_Sets', 'Train_Sets', 'CT'),
            os.path.join(base_dir, 'Train_Sets', 'CT'),
            os.path.join(base_dir, 'CT'),
        ]

        for candidate in candidate_roots:
            if not os.path.isdir(candidate):
                continue

            patient_dirs = [
                d for d in os.listdir(candidate)
                if os.path.isdir(os.path.join(candidate, d))
            ]

            for patient in patient_dirs:
                dicom_dir = os.path.join(candidate, patient, 'DICOM_anon')
                if os.path.isdir(dicom_dir):
                    return candidate

        raise FileNotFoundError(
            f"Unable to locate CHAOS CT subdirectories under {base_dir}. "
            "Ensure dataset_root points to the folder containing patient folders."
        )

    def __str__(self):
        return 'CHAOS(split=' + str(self.flag) + ')'

if __name__ == "__main__":
    import argparse
    from torch.utils.data import DataLoader

    parser = argparse.ArgumentParser()
    args = parser.parse_args()
    args.dataset = 'chaos'
    args.crop_size = 256
    
    # You might need to adjust the base_dir path depending on your project structure
    # It should point to the root of the 'chaos-dataset' directory
    # For example: base_dir = '/path/to/your/project/datasets/chaos-dataset'
    dataset = CHAOSegmentation(args, split="train")
    
    dataloader = DataLoader(dataset, batch_size=1, num_workers=2, shuffle=True)
    
    count = 0
    for i, sample in enumerate(dataloader):
        images, labels, _ = sample
        print(f"Image batch shape: {images.size()}")
        print(f"Label batch shape: {labels.size()}")

        image_np = images.numpy()[0][0] * 255
        image_np = image_np.astype(np.uint8)
        label_np = labels.numpy()[0].astype(np.uint8)
        
        image = Image.fromarray(image_np)
        # image.show("Image") # This will open many images, use for debugging one at a time
        
        label_np[label_np == 1] = 255
        label = Image.fromarray(label_np)
        # label.show("Label")
        
        print(f"Processed sample {i+1}")
        count += 1
        if count >= 5:
            print("Finished testing 5 samples.")
            break