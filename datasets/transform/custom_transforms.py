import torch
import random
import numpy as np
import torchvision.transforms.functional as tf
from torchvision import transforms as T
from PIL import Image, ImageOps, ImageFilter
import numbers
import cv2

class Compose(object):
    """Composes several augmentations together.
    Args:
        transforms (List[Transform]): list of transforms to compose.
    """

    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, img,mask):
        for t in self.transforms:
            img,mask = t(img,mask)
        return img,mask

class Totensor_Normalize(object):
    def __init__(self, mean=(0., 0., 0.), std=(1., 1., 1.),cvc=False):
        self.mean = mean
        self.std = std
        self.cvc=cvc

    def __call__(self, img,mask):
        # h w c ---> c h w    h w --> 1 h w tensor  input is PIL image type
        assert img.size == mask.size
        # conver PIL.Image to tensor and value range is 0~1
        img= tf.to_tensor(img)
        if not self.cvc:
            mask= torch.from_numpy(np.asarray(mask).astype(np.float32)).unsqueeze(0)
        else:
            mask= tf.to_tensor(mask)
        # normalize - ENABLED to prevent gradient explosion
        img = tf.normalize(img, mean=self.mean, std=self.std)
        
        # Safety check for NaN/Inf (can happen with corrupted images)
        if torch.isnan(img).any() or torch.isinf(img).any():
            # Replace NaN/Inf with zeros and log warning
            img = torch.nan_to_num(img, nan=0.0, posinf=1.0, neginf=0.0)
        if torch.isnan(mask).any() or torch.isinf(mask).any():
            mask = torch.nan_to_num(mask, nan=0.0, posinf=1.0, neginf=0.0)
        
        return img, mask
#################### Special Augmentations for Small Datasets #################################
class RandomGridDistortion(object):
    """Grid-based distortion augmentation - effective for medical imaging"""
    def __init__(self, num_steps=5, distort_limit=0.3, p=0.5):
        self.num_steps = num_steps
        self.distort_limit = distort_limit
        self.p = p
    
    def __call__(self, img, mask):
        if random.random() > self.p:
            return img, mask
        
        img_np = np.array(img)
        mask_np = np.array(mask)
        
        h, w = img_np.shape[:2]
        
        # Create grid
        x_steps = np.linspace(0, w, self.num_steps)
        y_steps = np.linspace(0, h, self.num_steps)
        
        # Add random distortion
        x_steps += np.random.uniform(-self.distort_limit * w / self.num_steps, 
                                      self.distort_limit * w / self.num_steps, 
                                      self.num_steps)
        y_steps += np.random.uniform(-self.distort_limit * h / self.num_steps, 
                                      self.distort_limit * h / self.num_steps, 
                                      self.num_steps)
        
        # Clip to valid range
        x_steps = np.clip(x_steps, 0, w-1)
        y_steps = np.clip(y_steps, 0, h-1)
        x_steps[0], x_steps[-1] = 0, w-1
        y_steps[0], y_steps[-1] = 0, h-1
        
        # Create mapping
        map_x = np.zeros((h, w), dtype=np.float32)
        map_y = np.zeros((h, w), dtype=np.float32)
        
        for i in range(h):
            for j in range(w):
                map_x[i, j] = np.interp(j, np.linspace(0, w-1, self.num_steps), x_steps)
                map_y[i, j] = np.interp(i, np.linspace(0, h-1, self.num_steps), y_steps)
        
        img_np = cv2.remap(img_np, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        mask_np = cv2.remap(mask_np, map_x, map_y, cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT_101)
        
        return Image.fromarray(img_np), Image.fromarray(mask_np)

class RandomSharpness(object):
    """Random sharpness adjustment"""
    def __init__(self, sharpness_range=(0.5, 2.0), p=0.5):
        self.sharpness_range = sharpness_range
        self.p = p
    
    def __call__(self, img, mask):
        if random.random() > self.p:
            return img, mask
        
        factor = random.uniform(*self.sharpness_range)
        img = tf.adjust_sharpness(img, factor)
        return img, mask

class RandomGamma(object):
    """Random gamma correction - useful for medical imaging"""
    def __init__(self, gamma_range=(0.7, 1.5), p=0.5):
        self.gamma_range = gamma_range
        self.p = p
    
    def __call__(self, img, mask):
        if random.random() > self.p:
            return img, mask
        
        gamma = random.uniform(*self.gamma_range)
        img = tf.adjust_gamma(img, gamma)
        return img, mask

class RandomCLAHE(object):
    """Contrast Limited Adaptive Histogram Equalization - great for medical images"""
    def __init__(self, clip_limit=2.0, tile_grid_size=(8, 8), p=0.5):
        self.clip_limit = clip_limit
        self.tile_grid_size = tile_grid_size
        self.p = p
    
    def __call__(self, img, mask):
        if random.random() > self.p:
            return img, mask
        
        img_np = np.array(img)
        
        # Convert to LAB color space
        lab = cv2.cvtColor(img_np, cv2.COLOR_RGB2LAB)
        l_channel = lab[:, :, 0]
        
        # Apply CLAHE to L channel
        clahe = cv2.createCLAHE(clipLimit=self.clip_limit, tileGridSize=self.tile_grid_size)
        lab[:, :, 0] = clahe.apply(l_channel)
        
        # Convert back to RGB
        img_np = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        
        return Image.fromarray(img_np), mask

########################### color shift #################################
class AdjustSaturation(object):
    def __init__(self, saturation=0.2):
        self.saturation = saturation
    def __call__(self, img,mask):
        assert img.size == mask.size
        img=tf.adjust_saturation(img,random.uniform(1 - self.saturation,1 + self.saturation))
        return img,mask

class AdjustHue(object):
    def __init__(self, hue=0.02):
        self.hue = hue
    def __call__(self, img,mask):
        assert img.size == mask.size
        img=tf.adjust_hue(img, random.uniform(-self.hue,self.hue))
        return img,mask

class AdjustBrightness(object):
    def __init__(self, bf=0.2):
        self.bf = bf
    def __call__(self, img,mask):
        assert img.size == mask.size
        img=tf.adjust_brightness(img,random.uniform(1 - self.bf,1 + self.bf))
        return img,mask

class AdjustContrast(object):
    def __init__(self, cf=0.2):
        self.cf = cf
    def __call__(self, img,mask):
        assert img.size == mask.size
        img=tf.adjust_contrast(img,random.uniform(1 - self.cf,1 + self.cf))
        return img,mask

class RandomGaussianBlur(object):
    def __call__(self, img,mask):
        assert img.size == mask.size
        if random.random() < 0.5:
            img = img.filter(ImageFilter.GaussianBlur(
                radius=random.random()))
        return img,mask

class RandomColorJitter(object):
    def __init__(self,brightness=0.2,contrast=0.2,hue=0.02):
        self.br=brightness
        self.co=contrast
        self.hue=hue
        self.color_transform=T.ColorJitter(brightness=self.br,contrast=self.co,hue=self.hue)
    def __call__(self, img,mask):
        assert img.size==mask.size
        if random.random() < 0.5:
            img=self.color_transform(img)
        return img,mask

############################# Morphological transform ###################################
class RandomHorizontalFlip(object):
    def __call__(self,img,mask):
        assert img.size==mask.size
        if random.random() < 0.5:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
            mask = mask.transpose(Image.FLIP_LEFT_RIGHT)
        return img,mask

class RandomVerticallyFlip(object):
    def __call__(self, img,mask):
        assert img.size == mask.size
        if random.random() < 0.5:
            img=img.transpose(Image.FLIP_TOP_BOTTOM)
            mask=mask.transpose(Image.FLIP_TOP_BOTTOM)
        return img,mask

class RandomRotate(object):
    def __init__(self, degree=180):
        ''' rotate rate number'''
        self.degree = degree
    def __call__(self, img,mask):
        assert img.size == mask.size
        rotate_degree = random.uniform(-1*self.degree, self.degree)
        img = img.rotate(rotate_degree, Image.BILINEAR)
        mask = mask.rotate(rotate_degree, Image.NEAREST)
        return img,mask


class RandomZoom(object):
    def __init__(self, size=2):
        ''' h,w zoom times size'''
        assert isinstance(size,tuple) or isinstance(size,list),"the type(size) is wrong !"
        self.h_times=size[0]
        self.w_times=size[1]

    def __call__(self, img,mask):
        assert img.size == mask.size
        # w,h
        if random.random() < 0.5:
            new_size = (int(img.size[0]*self.w_times), int(img.size[1]*self.h_times))
            img=img.resize(new_size, Image.BILINEAR)
            mask=mask.resize(new_size, Image.NEAREST)
        return img,mask

class PadToSquare(object):
    """Pad image and mask to a square by adding zeros on the shorter side (center-aligned).

    This preserves the original aspect ratio before a subsequent FixedResize,
    avoiding the geometric distortion that occurs when non-square images (e.g.
    CVC-ClinicDB 384×288) are naively stretched to a square target size.

    The image is padded with black (0) and the mask is padded with 0 (background).
    """

    def __call__(self, img, mask):
        assert img.size == mask.size, (
            "Image and mask sizes must match, got {} vs {}".format(img.size, mask.size)
        )
        w, h = img.size  # PIL uses (width, height)
        if w == h:
            return img, mask

        side = max(w, h)
        pad_left   = (side - w) // 2
        pad_right  = side - w - pad_left
        pad_top    = (side - h) // 2
        pad_bottom = side - h - pad_top

        # border order: (left, top, right, bottom)
        img  = ImageOps.expand(img,  border=(pad_left, pad_top, pad_right, pad_bottom), fill=0)
        mask = ImageOps.expand(mask, border=(pad_left, pad_top, pad_right, pad_bottom), fill=0)
        return img, mask


class FixedResize(object):
    def __init__(self, size=(224,224)):
        ''' input is resize (h ,w )'''
        assert isinstance(size,tuple) or isinstance(size,list),"the type(size) is wrong !"
        self.h=size[0]
        self.w=size[1]
    def __call__(self, img,mask):
        assert img.size == mask.size
        img=img.resize((self.w,self.h), Image.BILINEAR)
        mask=mask.resize((self.w,self.h), Image.NEAREST)
        return img,mask

class RandomScaleCrop(object):
    def __init__(self, crop_size=256, base_size=300,fill=0):
        self.base_size = base_size
        self.crop_size = crop_size
        self.fill = fill

    def __call__(self, img,mask):
        # random scale (short edge)
        assert img.size == mask.size
        short_size = random.randint(int(self.base_size * 0.5), int(self.base_size * 2.0))
        w, h = img.size
        if h > w:
            ow = short_size
            oh = int(1.0 * h * ow / w)
        else:
            oh = short_size
            ow = int(1.0 * w * oh / h)
        img = img.resize((ow, oh), Image.BILINEAR)
        mask = mask.resize((ow, oh), Image.NEAREST)
        # pad crop
        if short_size < self.crop_size:
            padh = self.crop_size - oh if oh < self.crop_size else 0
            padw = self.crop_size - ow if ow < self.crop_size else 0
            img = ImageOps.expand(img, border=(0, 0, padw, padh), fill=0)
            mask = ImageOps.expand(mask, border=(0, 0, padw, padh), fill=self.fill)
        # random crop crop_size
        w, h = img.size
        x1 = random.randint(0, w - self.crop_size)
        y1 = random.randint(0, h - self.crop_size)
        img = img.crop((x1, y1, x1 + self.crop_size, y1 + self.crop_size))
        mask = mask.crop((x1, y1, x1 + self.crop_size, y1 + self.crop_size))
        return img,mask

# fixed center crop
class FixScaleCrop(object):
    def __init__(self, crop_size=256):
        self.crop_size = crop_size

    def __call__(self, img,mask):
        assert img.size == mask.size
        w, h = img.size
        if w > h:
            oh = self.crop_size
            ow = int(1.0 * w * oh / h)
        else:
            ow = self.crop_size
            oh = int(1.0 * h * ow / w)
        img = img.resize((ow, oh), Image.BILINEAR)
        mask = mask.resize((ow, oh), Image.NEAREST)
        # center crop
        w, h = img.size
        x1 = int(round((w - self.crop_size) / 2.))
        y1 = int(round((h - self.crop_size) / 2.))
        img = img.crop((x1, y1, x1 + self.crop_size, y1 + self.crop_size))
        mask = mask.crop((x1, y1, x1 + self.crop_size, y1 + self.crop_size))
        return img,mask

class Pad(object):
    """Pads the given PIL.Image on all sides with the given "pad" value"""

    def __init__(self, padding, fill=0):
        assert isinstance(padding, numbers.Number)
        assert isinstance(fill, numbers.Number) or isinstance(fill, str) or isinstance(fill, tuple)
        self.padding = padding
        self.fill = fill

    def __call__(self, img,mask):
        assert img.size == mask.size
        img=ImageOps.expand(img, border=self.padding, fill=self.fill)
        mask=ImageOps.expand(mask, border=self.padding, fill=self.fill)
        return img,mask

#################### Special transformation #################################
class RandomElasticTransform(object): #随机弹性变换
    def __init__(self, alpha = 1.5, sigma=0.07, img_type='L'):
        self.alpha = alpha
        self.sigma = sigma
        self.img_type = img_type

    def _elastic_transform(self, img, mask):
        # convert to numpy
        img = np.array(img)  # hxwxc or hxw
        mask = np.array(mask)  # hxw (grayscale)
        
        img_shape = img.shape
        mask_shape = mask.shape
        
        # Use height and width for transformation
        h, w = img_shape[0], img_shape[1]
        alpha = self.alpha * h
        sigma = self.sigma * h

        x, y = np.meshgrid(np.arange(h), np.arange(w), indexing='ij')
        blur_size = int(4 * sigma) | 1
        dx = cv2.GaussianBlur((np.random.rand(h, w) * 2 - 1), ksize=(blur_size, blur_size), sigmaX=sigma) * alpha
        dy = cv2.GaussianBlur((np.random.rand(h, w) * 2 - 1), ksize=(blur_size, blur_size), sigmaX=sigma) * alpha

        map_x = (x + dx).astype(np.float32)
        map_y = (y + dy).astype(np.float32)
        # convert map
        map_x, map_y = cv2.convertMaps(map_x, map_y, cv2.CV_16SC2)

        # Remap image and mask separately with their own shapes
        img = cv2.remap(img, map_y, map_x, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT).reshape(img_shape)
        mask = cv2.remap(mask, map_y, map_x, interpolation=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT).reshape(mask_shape)

        img = Image.fromarray(img, mode=self.img_type)
        mask = Image.fromarray(mask.astype(np.float32), mode='F')
        return img, mask

    def __call__(self, img, mask):
        """Elastic deformation of images as described in [Simard2003]_.
        .. [Simard2003] Simard, Steinkraus and Platt, "Best Practices for
           Convolutional Neural Networks applied to Visual Document Analysis", in
           Proc. of the International Conference on Document Analysis and
           Recognition, 2003.
        """
        assert img.size == mask.size
        if random.random() < 0.5:
            return self._elastic_transform(img, mask)
        else:
            return img, mask