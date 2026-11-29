import numpy as np
import torch
import torch.utils.data as data
import torch.nn.functional as F
import logging
import os
import re
import copy
import math
import random
from pathlib import Path
from glob import glob
import os.path as osp
from crossdd.data.utils import frame_utils
from crossdd.data.utils.augmentor import QuadAugmentor

class QuadDataset(data.Dataset):

    def __init__(self, datatype, gt_types, aug_params=None, sparse=False, reader=None, lrtb='', is_test=False, image_set='train', preprocess_params=None):
        self.augmentor = None
        self.sparse = sparse
        if aug_params is not None and 'crop_size' in aug_params:
            if sparse:
                raise NotImplementedError('Not implemented yet')
            else:
                print('Using QuadAugmentor with crop_size:', aug_params['crop_size'])
                self.augmentor = QuadAugmentor(**aug_params)
        if reader is None:
            self.disparity_reader = frame_utils.read_gen
        else:
            self.disparity_reader = reader
        if datatype == 'dual':
            self.lrtb_image_num = 2
        elif datatype == 'quad':
            self.lrtb_image_num = 4
        self.preprocess_params = preprocess_params
        self.gt_types = gt_types
        self.init_seed = False
        self.disparity_list = []
        self.image_list = []
        self.lrtb = lrtb
        self.image_set = image_set

    def _crop(self, img: torch.Tensor, crop_h: int, crop_w: int) -> torch.Tensor:
        (h, w) = (img.shape[-2], img.shape[-1])
        h_start = h // 2 - crop_h // 2
        h_end = h_start + crop_h
        w_start = w // 2 - crop_w // 2
        w_end = w_start + crop_w
        return img[..., h_start:h_end, w_start:w_end]

    def _resize(self, img: torch.Tensor, resize_h: int, resize_w: int) -> torch.Tensor:
        if img.dim() == 3:
            return F.interpolate(img.unsqueeze(0), size=(resize_h, resize_w), mode='bilinear', align_corners=False).squeeze(0)
        elif img.dim() == 4:
            return F.interpolate(img, size=(resize_h, resize_w), mode='bilinear', align_corners=False)
        else:
            raise ValueError('Invalid dimension of input image img.dim() :', img.dim())

    def preprocess(self, items, crop_h, crop_w, resize_h, resize_w):
        """
        Preprocess the items.
        First crop and resize cropped part into desginated size.
        """
        image_list = []
        image_list.append(items['center'])
        image_list.append(items['lrtb_list'])
        if 'disp' in items:
            image_list.append(items['disp'])
        if 'inv_depth' in items:
            image_list.append(items['inv_depth'])
        if 'AiF' in items:
            image_list.append(items['AiF'])
        image_list = list(map(lambda x: self._crop(x, crop_h, crop_w), image_list))
        image_list = list(map(lambda x: self._resize(x, resize_h, resize_w), image_list))
        items['center'] = image_list.pop(0)
        items['lrtb_list'] = image_list.pop(0)
        if 'disp' in items:
            items['disp'] = image_list.pop(0)
        if 'inv_depth' in items:
            items['inv_depth'] = image_list.pop(0)
        if 'AiF' in items:
            items['AiF'] = image_list.pop(0)
        return items

    def __getitem__(self, index):
        """
        Retrieve an item from the dataset at the specified index.
        Parameters:
        index (int): The index of the item to retrieve.
        Returns:
        dict: A dictionary containing the following keys:
            - 'image_list': The list of image paths corresponding to the index.
            - 'center': The center image as a torch tensor of shape (3, H, W).
            - 'lrtb_list': A list of left, right, top, and bottom images as a torch tensor of shape (image_num, 3, H, W).
            - 'disp' (optional): The disparity map as a torch tensor of shape (1, H, W), if 'disp' is in self.gt_types.
            - 'disp_valid' (optional): A validity mask for the disparity map as a torch tensor of shape (1, H, W), if 'disp' is in self.gt_types.
            - 'inv_depth' (optional): The inverse depth map as a torch tensor of shape (1, H, W), if 'inv_depth' is in self.gt_types.
            - 'inv_depth_valid' (optional): A validity mask for the inverse depth map as a torch tensor of shape (1, H, W), if 'inv_depth' is in self.gt_types.
            - 'AiF' (optional): The all-in-focus image as a torch tensor of shape (3, H, W), if 'AiF' is in self.gt_types.
        
        """
        if not self.init_seed:
            worker_info = torch.utils.data.get_worker_info()
            if worker_info is not None:
                torch.manual_seed(worker_info.id)
                np.random.seed(worker_info.id)
                random.seed(worker_info.id)
                self.init_seed = True
        index = index % len(self.image_list)
        center = frame_utils.read_gen(self.image_list[index][0])
        center = np.array(center).astype(np.uint8)[..., :3]
        lrtb_list = []
        for i in range(1, self.lrtb_image_num + 1):
            img = frame_utils.read_gen(self.image_list[index][i])
            img = np.array(img).astype(np.uint8)[..., :3]
            lrtb_list.append(img)
        if 'disp' in self.gt_types:
            disp = self.disparity_reader(self.disparity_list[index])
            disp = np.expand_dims(-disp, axis=-1)
            disp_valid = np.abs(disp) < 512
        if 'inv_depth' in self.gt_types:
            inv_depth = self.disparity_reader(self.inv_depth_list[index])
            inv_depth = np.expand_dims(inv_depth, axis=-1)
            inv_depth_valid = inv_depth > 0
        i = self.lrtb_image_num + 1
        if 'AiF' in self.gt_types:
            AiF = frame_utils.read_gen(self.image_list[index][i])
            AiF = np.array(AiF).astype(np.uint8)[..., :3]
        items = {}
        items['center'] = center
        items['lrtb_list'] = lrtb_list
        if 'disp' in self.gt_types:
            items['disp'] = disp
        if 'inv_depth' in self.gt_types:
            items['inv_depth'] = inv_depth
        if 'AiF' in self.gt_types:
            items['AiF'] = AiF
        if self.augmentor is not None:
            if self.sparse:
                raise NotImplementedError('Not implemented yet')
                items = self.augmentor(items)
            else:
                items = self.augmentor(items)
        items['lrtb_list'] = np.stack(items['lrtb_list'][0:self.lrtb_image_num], axis=-1)
        items['center'] = torch.from_numpy(items['center']).permute(2, 0, 1).float()
        items['lrtb_list'] = torch.from_numpy(items['lrtb_list']).permute(3, 2, 0, 1).float()
        if 'disp' in self.gt_types:
            items['disp'] = torch.from_numpy(items['disp']).permute(2, 0, 1).float()
        if 'inv_depth' in self.gt_types:
            items['inv_depth'] = torch.from_numpy(items['inv_depth']).permute(2, 0, 1).float()
        if 'AiF' in self.gt_types:
            items['AiF'] = torch.from_numpy(items['AiF']).permute(2, 0, 1).float()
        if self.preprocess_params is not None:
            items = self.preprocess(items, **self.preprocess_params)
        if 'disp' in self.gt_types:
            items['disp_valid'] = torch.ones(1, items['disp'].shape[-2], items['disp'].shape[-1]).float()
        if 'inv_depth' in self.gt_types:
            items['inv_depth_valid'] = torch.ones(1, items['inv_depth'].shape[-2], items['inv_depth'].shape[-1]).float()
        return items

    def __mul__(self, v):
        copy_of_self = copy.deepcopy(self)
        copy_of_self.image_list = v * copy_of_self.image_list
        copy_of_self.disparity_list = v * copy_of_self.disparity_list
        return copy_of_self

    def __len__(self):
        return len(self.image_list)

class QPD(QuadDataset):

    def __init__(self, datatype='dual', gt_types=['disp', 'AiF'], aug_params=None, root='', image_set='train', preprocess_params=None):
        super(QPD, self).__init__(aug_params=aug_params, datatype=datatype, gt_types=gt_types, sparse=False, lrtb='', image_set=image_set, preprocess_params=preprocess_params)
        print(aug_params, datatype, gt_types, root, image_set, preprocess_params)
        assert os.path.exists(root)
        imagel_list = sorted(glob(os.path.join(root, image_set + '_l', 'source', 'seq_*/*.png')))
        imager_list = sorted(glob(os.path.join(root, image_set + '_r', 'source', 'seq_*/*.png')))
        imagec_list = sorted(glob(os.path.join(root, image_set + '_c', 'source', 'seq_*/*.png')))
        images_list = sorted(glob(os.path.join(root, image_set + '_c', 'target', 'seq_*/*.png')))
        disp_list = sorted(glob(os.path.join(root, image_set + '_c', 'target_disp', 'seq_*/*.npy')))
        if datatype != 'dual':
            raise ValueError('CrossDD uses dual-pixel inputs')
        lists = [imagec_list, imagel_list, imager_list, images_list, disp_list]
        if not lists[0] or len(set(map(len, lists))) != 1:
            raise ValueError('Missing or inconsistent QPD files')
        for (imgc, imgl, imgr, imgs, disp) in zip(*lists):
            self.image_list.append([imgc, imgl, imgr, imgs])
            self.disparity_list.append(disp)
        self.image_list = self.image_list
        self.disparity_list = self.disparity_list
import cv2
import torchvision.transforms as transforms
