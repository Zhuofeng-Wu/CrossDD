"""CrossDD, with eight recurrent updates and eight unshared CRR modules."""
from types import SimpleNamespace
import torch
from torch import nn
import torch.nn.functional as F
from .backbone.extractor import BasicEncoder, MultiBasicEncoder
from .backbone.update import BasicMultiUpdateBlock
from .backbone.corr import CorrBlock1D
from .backbone.FFA import Group, default_conv
from .backbone.utils import coords_grid
from .refinement import CrossReferenceRefinement

class CrossDD(nn.Module):

    def __init__(self, dataset='qpd', stage=2):
        super().__init__()
        if dataset not in ('qpd', 'dp5k') or stage not in (1, 2):
            raise ValueError('Expected dataset=qpd/dp5k and stage=1/2')
        (self.dataset, self.stage) = (dataset, stage)
        self.args = SimpleNamespace(hidden_dims=[128] * 3, n_gru_layers=3, corr_levels=4, corr_radius=4, n_downsample=2, input_image_num=2, extra_mode='none', ca_mode='ds_d', gru_mode='none', iter_mode='d')
        if stage == 2:
            self.crr_modules = nn.ModuleList([CrossReferenceRefinement(clamp01=dataset == 'dp5k') for _ in range(8)])
        self.cnet = MultiBasicEncoder(output_dim=[[128] * 3, [128] * 3], norm_fn='batch', downsample=2)
        self.update_block = BasicMultiUpdateBlock(self.args, hidden_dims=[128] * 3)
        self.context_zqr_convs = nn.ModuleList([nn.Conv2d(128, 384, 3, padding=1) for _ in range(3)])
        self.FFAGroup = Group(conv=default_conv, dim=72, kernel_size=3, blocks=3)
        self.fnet = BasicEncoder(output_dim=256, norm_fn='instance', downsample=2)

    def upsample_disparity(self, flow, mask):
        (n, channels, height, width) = flow.shape
        mask = torch.softmax(mask.view(n, 1, 9, 4, 4, height, width), dim=2)
        up = F.unfold(4 * flow, [3, 3], padding=1).view(n, channels, 9, 1, 1, height, width)
        up = torch.sum(mask * up, dim=2).permute(0, 1, 4, 2, 5, 3)
        return up.reshape(n, channels, 4 * height, 4 * width)

    def forward(self, center, left_right, iters=8, test_mode=False):
        if iters != 8:
            raise ValueError('Released CrossDD uses exactly 8 iterations')
        if center.shape[-2] % 32 or center.shape[-1] % 32:
            raise ValueError('Image height and width must be divisible by 32')
        sharp = center.clone()
        context = self.cnet(center, num_layers=3)
        features = self.fnet([center, left_right])
        (fmap1, fmap2) = (features[0], torch.stack(features[1:], dim=1))
        hidden = [torch.tanh(x[0]) for x in context]
        inputs = [torch.relu(x[1]) for x in context]
        inputs = [list(conv(x).split(split_size=conv.out_channels // 3, dim=1)) for (x, conv) in zip(inputs, self.context_zqr_convs)]
        corr_fn = CorrBlock1D(fmap1.float(), fmap2.float(), radius=4, num_levels=4, input_image_num=2)
        (n, _, h, w) = hidden[0].shape
        coords0 = coords_grid(n, h, w).to(center.device)
        coords1 = coords_grid(n, h, w).to(center.device)
        (backbone_predictions, refined_predictions, image_predictions) = ([], [], [])
        for iteration in range(8):
            coords1 = coords1.detach()
            corr = self.FFAGroup(corr_fn(coords1, coords0))
            flow = coords1 - coords0
            (hidden, mask, delta) = self.update_block(hidden, inputs, corr, flow, iter32=True, iter16=True)
            delta[:, 1] = 0.0
            coords1 = coords1 + delta
            disparity = self.upsample_disparity(coords1 - coords0, mask[:, :144])[:, :1]
            if not test_mode:
                backbone_predictions.append(disparity)
            if self.stage == 2:
                (refined, sharp) = self.crr_modules[iteration](sharp.detach(), disparity.detach(), left_right)
                low = F.interpolate(refined, size=coords1.shape[-2:], mode='bilinear', align_corners=True) / 4
                coords1 = torch.cat([coords0[:, :1] + low, coords0[:, 1:2]], dim=1)
                if not test_mode:
                    refined_predictions.append(refined)
                    image_predictions.append(sharp)
            else:
                refined = disparity
        if test_mode:
            return (coords1 - coords0, None, refined, sharp)
        return (backbone_predictions, None, refined_predictions, image_predictions)
