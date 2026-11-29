import numpy as np
import random
import warnings
import os
import time
from glob import glob
from skimage import color, io
from PIL import Image
import cv2
cv2.setNumThreads(0)
cv2.ocl.setUseOpenCL(False)
import torch
from torchvision.transforms import ColorJitter, functional, Compose
import torch.nn.functional as F

class AdjustGamma(object):

    def __init__(self, gamma_min, gamma_max, gain_min=1.0, gain_max=1.0):
        (self.gamma_min, self.gamma_max, self.gain_min, self.gain_max) = (gamma_min, gamma_max, gain_min, gain_max)

    def __call__(self, sample):
        gain = random.uniform(self.gain_min, self.gain_max)
        gamma = random.uniform(self.gamma_min, self.gamma_max)
        return functional.adjust_gamma(sample, gamma, gain)

    def __repr__(self):
        return f'Adjust Gamma {self.gamma_min}, ({self.gamma_max}) and Gain ({self.gain_min}, {self.gain_max})'

class QuadAugmentor:

    def __init__(self, crop_size, asymmetric_color_aug_prob=0.2, eraser_aug_prob=0.5, min_scale=-0.2, max_scale=0.5, do_flip=True, yjitter=False, brightness=0.4, contrast=0.4, hue=0.5 / 3.14, saturation_range=[0.6, 1.4], gamma=[1, 1, 1, 1]):
        self.crop_size = crop_size
        self.min_scale = min_scale
        self.max_scale = max_scale
        self.spatial_aug_prob = 1.0
        self.stretch_prob = 0.8
        self.max_stretch = 0.2
        self.yjitter = yjitter
        self.do_flip = do_flip
        self.h_flip_prob = 0.5
        self.v_flip_prob = 0.1
        self.photo_aug = Compose([ColorJitter(brightness=brightness, contrast=contrast, saturation=saturation_range, hue=hue), AdjustGamma(*gamma)])
        self.asymmetric_color_aug_prob = asymmetric_color_aug_prob
        self.eraser_aug_prob = eraser_aug_prob

    def color_transform(self, img_list):
        """ Photometric augmentation """
        img_len = len(img_list)
        new_img_list = []
        if np.random.rand() < self.asymmetric_color_aug_prob:
            for i in range(img_len):
                new_img_list.append(np.array(self.photo_aug(Image.fromarray(img_list[i])), dtype=np.uint8))
        else:
            image_stack = np.concatenate(img_list, axis=0)
            image_stack = np.array(self.photo_aug(Image.fromarray(image_stack)), dtype=np.uint8)
            new_img_list = np.split(image_stack, img_len, axis=0)
        return new_img_list

    def eraser_transform(self, img_list, bounds=[50, 100]):
        """ Occlusion augmentation """
        (ht, wd) = img_list[0].shape[:2]
        img_len = len(img_list)
        if np.random.rand() < self.eraser_aug_prob:
            for i in range(img_len):
                mean_color = np.mean(img_list[i].reshape(-1, 3), axis=0)
                for _ in range(np.random.randint(1, 3)):
                    x0 = np.random.randint(0, wd)
                    y0 = np.random.randint(0, ht)
                    dx = np.random.randint(bounds[0], bounds[1])
                    dy = np.random.randint(bounds[0], bounds[1])
                    img_list[i][y0:y0 + dy, x0:x0 + dx, :] = mean_color
        return img_list

    def spatial_transform_img(self, img_list):
        (ht, wd) = img_list[0].shape[:2]
        img_len = len(img_list)
        min_scale = np.maximum((self.crop_size[0] + 8) / float(ht), (self.crop_size[1] + 8) / float(wd))
        scale = 2 ** np.random.uniform(self.min_scale, self.max_scale)
        scale_x = scale
        scale_y = scale
        if np.random.rand() < self.stretch_prob:
            scale_x *= 2 ** np.random.uniform(-self.max_stretch, self.max_stretch)
            scale_y *= 2 ** np.random.uniform(-self.max_stretch, self.max_stretch)
        scale_x = np.clip(scale_x, min_scale, None)
        scale_y = np.clip(scale_y, min_scale, None)
        if np.random.rand() < self.spatial_aug_prob:
            for i in range(img_len):
                img_list[i] = cv2.resize(img_list[i], None, fx=scale_x, fy=scale_y, interpolation=cv2.INTER_LINEAR)
        if self.do_flip:
            if np.random.rand() < self.h_flip_prob and self.do_flip == 'hf':
                for i in range(img_len):
                    img_list[i] = img_list[i][:, ::-1]
            if np.random.rand() < self.v_flip_prob and self.do_flip == 'v':
                for i in range(img_len):
                    img_list[i] = img_list[i][::-1, :]
        if self.yjitter:
            y0 = np.random.randint(2, img_list[0].shape[0] - self.crop_size[0] - 2)
            x0 = np.random.randint(2, img_list[0].shape[1] - self.crop_size[1] - 2)
            y1 = y0 + np.random.randint(-2, 2 + 1)
            for i in range(img_len):
                img_list[i] = img_list[i][y0:y0 + self.crop_size[0], x0:x0 + self.crop_size[1]]
        else:
            y0 = np.random.randint(0, img_list[0].shape[0] - self.crop_size[0])
            x0 = np.random.randint(0, img_list[0].shape[1] - self.crop_size[1])
            for i in range(img_len):
                img_list[i] = img_list[i][y0:y0 + self.crop_size[0], x0:x0 + self.crop_size[1]]
        return img_list

    def spatial_transform(self, img_list, flow):
        (ht, wd) = img_list[0].shape[:2]
        img_len = len(img_list)
        min_scale = np.maximum((self.crop_size[0] + 8) / float(ht), (self.crop_size[1] + 8) / float(wd))
        scale = 2 ** np.random.uniform(self.min_scale, self.max_scale)
        scale_x = scale
        scale_y = scale
        if np.random.rand() < self.stretch_prob:
            scale_x *= 2 ** np.random.uniform(-self.max_stretch, self.max_stretch)
            scale_y *= 2 ** np.random.uniform(-self.max_stretch, self.max_stretch)
        scale_x = np.clip(scale_x, min_scale, None)
        scale_y = np.clip(scale_y, min_scale, None)
        if np.random.rand() < self.spatial_aug_prob:
            for i in range(img_len):
                img_list[i] = cv2.resize(img_list[i], None, fx=scale_x, fy=scale_y, interpolation=cv2.INTER_LINEAR)
            flow = cv2.resize(flow, None, fx=scale_x, fy=scale_y, interpolation=cv2.INTER_LINEAR)
            flow = flow * [scale_x, scale_y]
        if self.do_flip:
            if np.random.rand() < self.h_flip_prob and self.do_flip == 'hf':
                for i in range(img_len):
                    img_list[i] = img_list[i][:, ::-1]
                flow = flow[:, ::-1] * [-1.0, 1.0]
            if np.random.rand() < self.v_flip_prob and self.do_flip == 'v':
                for i in range(img_len):
                    img_list[i] = img_list[i][::-1, :]
                flow = flow[::-1, :] * [1.0, -1.0]
        if self.yjitter:
            y0 = np.random.randint(2, img_list[0].shape[0] - self.crop_size[0] - 2)
            x0 = np.random.randint(2, img_list[0].shape[1] - self.crop_size[1] - 2)
            y1 = y0 + np.random.randint(-2, 2 + 1)
            for i in range(img_len):
                img_list[i] = img_list[i][y0:y0 + self.crop_size[0], x0:x0 + self.crop_size[1]]
            flow = flow[y0:y0 + self.crop_size[0], x0:x0 + self.crop_size[1]]
        else:
            y0 = np.random.randint(0, img_list[0].shape[0] - self.crop_size[0])
            x0 = np.random.randint(0, img_list[0].shape[1] - self.crop_size[1])
            for i in range(img_len):
                img_list[i] = img_list[i][y0:y0 + self.crop_size[0], x0:x0 + self.crop_size[1]]
            flow = flow[y0:y0 + self.crop_size[0], x0:x0 + self.crop_size[1]]
        return (img_list, flow)

    def list_to_dict(self, img_list, keys):
        items = {}
        if 'AiF' in keys:
            items['AiF'] = img_list.pop(0)
        items['center'] = img_list[0]
        items['lrtb_list'] = img_list[1:]
        return items

    def __call__(self, items):
        items_keys = items.keys()
        if 'disp' in items:
            disp = items['disp']
        if 'AiF' in items_keys:
            img_list = [items['AiF']] + [items['center']] + items['lrtb_list']
            img_list = self.color_transform(img_list)
            img_AiF = img_list[0]
            img_list = self.eraser_transform(img_list[1:])
            img_list = [img_AiF] + img_list
        else:
            img_list = [items['center']] + items['lrtb_list']
            img_list = self.color_transform(img_list)
            img_list = self.eraser_transform(img_list)
        if 'disp' in items:
            flow = np.concatenate([disp, np.zeros_like(disp)], axis=-1)
            (img_list, flow) = self.spatial_transform(img_list, flow)
            disp = flow[:, :, :1]
        else:
            img_list = self.spatial_transform_img(img_list)
        items_new = {}
        items_new = self.list_to_dict(img_list, items_keys)
        if 'disp' in items:
            items_new['disp'] = disp
        return items_new
