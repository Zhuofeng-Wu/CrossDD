import os
import glob
import h5py
import torch
import numpy as np
import cv2
from torch.utils.data import Dataset
import re

def load_image_16bit(path):
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(path)
    if len(img.shape) == 2:
        img = img[:, :, None]
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32)
    return torch.from_numpy(img).permute(2, 0, 1)

def load_depth_16bit(path):
    depth = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if depth is None:
        raise FileNotFoundError(path)
    depth = depth.astype(np.float32)
    return torch.from_numpy(depth).unsqueeze(0)

def load_blacklist(txt_path):
    blacklist = set()
    if not os.path.exists(txt_path):
        print(f'[WARN] blacklist file not found: {txt_path}')
        return blacklist
    with open(txt_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            m = re.match('Scene\\s+(\\d+)\\s+(cam[01])', line)
            if m:
                scene_id = m.group(1)
                cam = m.group(2)
                blacklist.add((scene_id, cam))
    print(f'[INFO] Loaded blacklist: {len(blacklist)} items')
    return blacklist

class DP5KDataset(Dataset):

    def __init__(self, root_dir, crop_size=512, split='train', scale_range=(0.8, 1.2), scale_step=0.1, blacklist_txt=None, depth_type='dep.png', fn=2.0, crop_side=True):
        self.root_dir = os.path.join(root_dir, split)
        print(f'[INFO] Initializing DP5KDataset with root_dir={self.root_dir}, split={split}, crop_size={crop_size}, scale_range={scale_range}, depth_type={depth_type}, fn={fn}')
        self.samples = []
        self.crop_size = crop_size
        self.split = split
        self.scale_range = scale_range
        self.scale_step = scale_step
        self.depth_type = depth_type
        self.fn = float(fn)
        self.crop_side = crop_side
        self.fn_str = str(int(self.fn)) if self.fn.is_integer() else str(self.fn)
        if fn == 2.0:
            self.K = 33.6669
        elif fn == 4.0:
            self.K = 30.418247053359053
        else:
            raise ValueError(f'Unsupported fn value: {fn}')
        if blacklist_txt is None:
            blacklist_txt = os.path.join(root_dir, 'blacklist.txt')
        self.blacklist = load_blacklist(blacklist_txt) if blacklist_txt else set()
        self._load_samples()

    def _load_samples(self):
        for scene_id in sorted(os.listdir(self.root_dir)):
            scene_dir = os.path.join(self.root_dir, scene_id)
            if not os.path.isdir(scene_dir):
                continue
            for cam in ['cam0']:
                if (scene_id, cam) in self.blacklist:
                    print(f'[SKIP] blacklist: Scene {scene_id} {cam}')
                    continue
                cam_dir = os.path.join(scene_dir, cam)
                depth_file = os.path.join(cam_dir, self.depth_type)
                mask_file = os.path.join(cam_dir, 'dep.png')
                if not os.path.exists(depth_file):
                    continue
                meta_file = os.path.join(scene_dir, 'meta_data.h5')
                if not os.path.exists(meta_file):
                    continue
                with h5py.File(meta_file, 'r') as f:
                    focus_dis_0 = float(f['focus_dis_0'][()])
                    focus_dis_1 = float(f['focus_dis_1'][()])
                center_imgs = glob.glob(os.path.join(cam_dir, f'FN_{self.fn_str}_c.png'))
                for c_path in sorted(center_imgs):
                    fn = os.path.basename(c_path).split('_')[1]
                    left_path = os.path.join(cam_dir, f'FN_{fn}_l.png')
                    right_path = os.path.join(cam_dir, f'FN_{fn}_r.png')
                    clear_path = os.path.join(cam_dir, 'FN_22.png')
                    if not all((os.path.exists(p) for p in [left_path, right_path, clear_path])):
                        continue
                    self.samples.append({'scene': scene_id, 'cam': cam, 'fn': float(fn), 'center': c_path, 'left': left_path, 'right': right_path, 'clear': clear_path, 'depth': depth_file, 'mask': mask_file, 'focus_dis': focus_dis_0 if cam == 'cam0' else focus_dis_1})
        print(f"[INFO] Loaded {len(self.samples)} samples for split '{self.split}' (after blacklist filtering)")

    def __len__(self):
        return len(self.samples)

    def get_random_transform_params(self, original_size):
        (h, w) = original_size
        (min_scale, max_scale) = self.scale_range
        scale = np.random.uniform(min_scale, max_scale)
        new_h = int(round(h * scale / 2) * 2)
        new_w = int(round(w * scale / 2) * 2)
        new_h = max(new_h, self.crop_size)
        new_w = max(new_w, self.crop_size)
        crop_y = np.random.randint(0, new_h - self.crop_size + 1)
        crop_x = np.random.randint(0, new_w - self.crop_size + 1)
        flip_vertical = np.random.random() < 0.5
        flip_horizontal = np.random.random() < 0.5
        return {'scale': scale, 'new_size': (new_h, new_w), 'crop_pos': (crop_y, crop_x), 'flip_vertical': flip_vertical, 'flip_horizontal': flip_horizontal}

    def apply_transform(self, tensor, params, type='img'):
        if type == 'disparity' or type == 'depth' or type == 'mask':
            img = tensor.squeeze(0).numpy()
        else:
            img = tensor.permute(1, 2, 0).numpy()
        (new_h, new_w) = params['new_size']
        interpolation = cv2.INTER_LINEAR if type == 'disparity' else cv2.INTER_CUBIC
        img = cv2.resize(img, (new_w, new_h), interpolation)
        if type == 'disparity':
            img = img * params['scale']
        (crop_y, crop_x) = params['crop_pos']
        img = img[crop_y:crop_y + self.crop_size, crop_x:crop_x + self.crop_size]
        if params['flip_vertical']:
            img = cv2.flip(img, 0)
        if params['flip_horizontal']:
            img = cv2.flip(img, 1)
        if type == 'disparity' or type == 'depth' or type == 'mask':
            return torch.from_numpy(img).unsqueeze(0).float()
        else:
            if len(img.shape) == 2:
                img = img[:, :, None]
            if img.shape[2] == 1:
                img = np.repeat(img, 3, axis=2)
            return torch.from_numpy(img).permute(2, 0, 1).float()

    def depth_to_disparity(self, depth, K, fd, fn):
        mask = (depth > 0).float()
        return (K * (1 / fn) * ((depth - fd) / (fd * depth + 1e-06 * (1 - mask))) * mask, mask)

    def __getitem__(self, idx):
        item = self.samples[idx]
        center = load_image_16bit(item['center']) / 65535.0
        left = load_image_16bit(item['left']) / 65535.0
        right = load_image_16bit(item['right']) / 65535.0
        clear = load_image_16bit(item['clear']) / 65535.0
        depth = load_depth_16bit(item['depth']) / 1000.0
        mask = load_depth_16bit(item['mask']) != 0
        if self.crop_side:
            if item['cam'] == 'cam0':
                center = center[:, :, :1344]
                left = left[:, :, :1344]
                right = right[:, :, :1344]
                clear = clear[:, :, :1344]
                depth = depth[:, :, :1344]
                mask = mask[:, :, :1344]
            else:
                center = center[:, :, 336:]
                left = left[:, :, 336:]
                right = right[:, :, 336:]
                clear = clear[:, :, 336:]
                depth = depth[:, :, 336:]
                mask = mask[:, :, 336:]
        (disparity, m) = self.depth_to_disparity(depth, K=self.K, fd=item['focus_dis'] / 1000.0, fn=item['fn'])
        if self.split == 'train':
            mask = m
            (_, h, w) = center.shape
            transform_params = self.get_random_transform_params((h, w))
            center = self.apply_transform(center, transform_params)
            left = self.apply_transform(left, transform_params)
            right = self.apply_transform(right, transform_params)
            clear = self.apply_transform(clear, transform_params)
            disparity = self.apply_transform(disparity, transform_params, type='disparity')
            depth = self.apply_transform(depth, transform_params, type='depth')
            mask = self.apply_transform(mask, transform_params, type='mask')
        return {'center': center, 'left': left, 'right': right, 'clear': clear, 'depth': depth, 'mask': mask.bool(), 'disparity': disparity, 'fn': torch.tensor(item['fn'], dtype=torch.float32), 'focus_dis': torch.tensor(item['focus_dis'] / 1000.0, dtype=torch.float32), 'scene': item['scene'], 'cam': item['cam']}
