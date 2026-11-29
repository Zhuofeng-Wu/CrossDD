# Adapted from context_adjustment_layer.py; original notice:
# Copyright (c) 2020 Johns Hopkins University. All rights reserved.
import torch
from torch import nn, Tensor
from torch.nn.utils import weight_norm

class ImageGuidedDisparityRefinement(nn.Module):
    """
    Adjust the disp and occ based on image context, design loosely follows https://github.com/JiahuiYu/wdsr_ntire2018
    """

    def __init__(self, num_blocks=8, feature_dim=16, expansion=3):
        super().__init__()
        self.num_blocks = num_blocks
        self.in_conv = nn.Conv2d(4, feature_dim, kernel_size=3, padding=1)
        self.layers = nn.ModuleList([ImageGuidedResidualBlock(feature_dim, expansion) for _ in range(num_blocks)])
        self.out_conv = nn.Conv2d(feature_dim, 1, kernel_size=3, padding=1)

    def forward(self, disp_raw: Tensor, img: Tensor):
        feat = self.in_conv(torch.cat([disp_raw, img], dim=1))
        for layer in self.layers:
            feat = layer(feat, img)
        disp_res = self.out_conv(feat)
        disp_final = disp_raw + disp_res
        return disp_final

class DisparityGuidedImageRefinement(nn.Module):
    """
    Use disparity + (sharp_est + left + right) context to refine sharp_est.
    sharp_new = sharp_est + residual
    """

    def __init__(self, num_blocks=8, feature_dim=16, expansion=3, clamp01=True):
        super().__init__()
        self.clamp01 = clamp01
        in_ch = 1 + 3 + 3 + 3
        self.in_conv = nn.Conv2d(in_ch, feature_dim, kernel_size=3, padding=1)
        self.layers = nn.ModuleList([DisparityGuidedResidualBlock(feature_dim, expansion) for _ in range(num_blocks)])
        self.out_conv = nn.Conv2d(feature_dim, 3, kernel_size=3, padding=1)

    def forward(self, sharp_est: Tensor, disp: Tensor, left: Tensor, right: Tensor):
        assert sharp_est.ndim == 4 and sharp_est.shape[1] == 3
        assert left.shape == sharp_est.shape and right.shape == sharp_est.shape
        assert disp.ndim == 4 and disp.shape[1] == 1 and (disp.shape[0] == sharp_est.shape[0])
        assert disp.shape[2:] == sharp_est.shape[2:]
        x = torch.cat([disp, sharp_est, left, right], dim=1)
        feat = self.in_conv(x)
        for layer in self.layers:
            feat = layer(feat, disp)
        res = self.out_conv(feat)
        sharp_new = sharp_est + res
        if self.clamp01:
            sharp_new = sharp_new.clamp(0.0, 1.0)
        else:
            sharp_new = sharp_new.clamp(-1.0, 1.0)
        return sharp_new

class DisparityGuidedResidualBlock(nn.Module):

    def __init__(self, n_feats: int, expansion_ratio: int, res_scale: int=1.0):
        super(DisparityGuidedResidualBlock, self).__init__()
        self.res_scale = res_scale
        self.module = nn.Sequential(weight_norm(nn.Conv2d(n_feats + 1, n_feats * expansion_ratio, kernel_size=3, padding=1)), nn.ReLU(inplace=True), weight_norm(nn.Conv2d(n_feats * expansion_ratio, n_feats, kernel_size=3, padding=1)))

    def forward(self, x: torch.Tensor, disp: torch.Tensor):
        return x + self.module(torch.cat([disp, x], dim=1)) * self.res_scale

class ImageGuidedResidualBlock(nn.Module):

    def __init__(self, n_feats: int, expansion_ratio: int, res_scale: int=1.0):
        super(ImageGuidedResidualBlock, self).__init__()
        self.res_scale = res_scale
        self.module = nn.Sequential(weight_norm(nn.Conv2d(n_feats + 3, n_feats * expansion_ratio, kernel_size=3, padding=1)), nn.ReLU(inplace=True), weight_norm(nn.Conv2d(n_feats * expansion_ratio, n_feats, kernel_size=3, padding=1)))

    def forward(self, x: torch.Tensor, sharp: torch.Tensor):
        return x + self.module(torch.cat([sharp, x], dim=1)) * self.res_scale

class CrossReferenceRefinement(nn.Module):
    """DGIR followed by IGDR. Guidance detaches match the released weights."""

    def __init__(self, clamp01=True):
        super().__init__()
        self.dgir = DisparityGuidedImageRefinement(clamp01=clamp01)
        self.igdr = ImageGuidedDisparityRefinement()

    def forward(self, sharp, disparity, left_right):
        batch = left_right.shape[0] // 2
        sharp = self.dgir(sharp, disparity.detach(), left_right[:batch], left_right[batch:])
        disparity = self.igdr(disparity, sharp.detach())
        return (disparity, sharp)
