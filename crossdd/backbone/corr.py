import torch
import torch.nn.functional as F
from crossdd.backbone.utils import bilinear_sampler
try:
    import corr_sampler
except:
    pass
try:
    import alt_cuda_corr
except:
    pass

class CorrSampler(torch.autograd.Function):

    @staticmethod
    def forward(ctx, volume, coords, radius):
        ctx.save_for_backward(volume, coords)
        ctx.radius = radius
        (corr,) = corr_sampler.forward(volume, coords, radius)
        return corr

    @staticmethod
    def backward(ctx, grad_output):
        (volume, coords) = ctx.saved_tensors
        grad_output = grad_output.contiguous()
        (grad_volume,) = corr_sampler.backward(volume, coords, grad_output, ctx.radius)
        return (grad_volume, None, None)

class CorrBlock1D:

    def __init__(self, fmap1, fmap2, num_levels=4, radius=4, input_image_num=4):
        self.num_levels = num_levels
        self.radius = radius
        self.corr_pyramid = []
        self.input_image_num = input_image_num
        corr = CorrBlock1D.corr(fmap1, fmap2, input_image_num)
        for j in range(len(corr)):
            (batch, h, w, _, L) = corr[j].shape
            corr_temp = corr[j].reshape(batch * h * w, 1, 1, L)
            self.corr_pyramid.append(corr_temp)
            for i in range(self.num_levels - 1):
                corr_temp = F.avg_pool2d(corr_temp, [1, 2], stride=[1, 2])
                self.corr_pyramid.append(corr_temp)

    def __call__(self, coords, coords0):
        r = self.radius
        out_pyramid = []
        coords = coords[:, :1].permute(0, 2, 3, 1)
        coords0_tb = coords0[:, 1:].permute(0, 2, 3, 1)
        coords0 = coords0[:, :1].permute(0, 2, 3, 1)
        disp = coords - coords0
        (batch, h1, w1, _) = coords.shape
        for j in range(int(len(self.corr_pyramid) / self.num_levels)):
            for i in range(self.num_levels):
                corr = self.corr_pyramid[j * self.num_levels + i]
                dx = torch.linspace(-r, r, 2 * r + 1)
                dx = dx.view(2 * r + 1, 1).to(coords.device)
                if j == 0:
                    x0 = dx + (coords0 - disp).reshape(batch * h1 * w1, 1, 1, 1) / 2 ** i
                elif j == 1:
                    x0 = dx + coords.reshape(batch * h1 * w1, 1, 1, 1) / 2 ** i
                elif j == 2:
                    x0 = dx + (coords0_tb - disp).reshape(batch * h1 * w1, 1, 1, 1) / 2 ** i
                else:
                    x0 = dx + (coords0_tb + disp).reshape(batch * h1 * w1, 1, 1, 1) / 2 ** i
                y0 = torch.zeros_like(x0)
                coords_lvl = torch.cat([x0, y0], dim=-1)
                corr = bilinear_sampler(corr, coords_lvl)
                corr = corr.view(batch, h1, w1, -1)
                if j == 0 or j == 2:
                    corr = torch.flip(corr, dims=[3])
                out_pyramid.append(corr.permute(0, 3, 1, 2))
        out = torch.cat(out_pyramid, dim=1)
        return out.contiguous().float()

    @staticmethod
    def corr(fmap1, fmap2, input_image_num):
        if len(fmap1.shape) == 5:
            (B, S1, D, H1, W1) = fmap1.shape
            (_, S, _, H2, W2) = fmap2.shape
            corr_list = []
            for s in range(2):
                fmap1_m = fmap1[:, 0].permute(0, 2, 3, 1)
                fmap2_m = fmap2[:, s].permute(0, 2, 1, 3)
                corr = torch.matmul(fmap1_m, fmap2_m).unsqueeze(3).contiguous()
                corr_list.append(corr / torch.sqrt(torch.tensor(D).float()))
            for s in range(2, S):
                fmap1_m = fmap1[:, 1].permute(0, 3, 2, 1)
                fmap2_m = fmap2[:, s].permute(0, 3, 1, 2)
                corr = torch.matmul(fmap1_m, fmap2_m).permute(0, 2, 1, 3).unsqueeze(3).contiguous()
                corr_list.append(corr / torch.sqrt(torch.tensor(D).float()))
            return corr_list
        (B, D, H1, W1) = fmap1.shape
        (_, S, _, H2, W2) = fmap2.shape
        corr_list = []
        for s in range(2):
            fmap1_m = fmap1.permute(0, 2, 3, 1)
            fmap2_m = fmap2[:, s].permute(0, 2, 1, 3)
            corr = torch.matmul(fmap1_m, fmap2_m).unsqueeze(3).contiguous()
            corr_list.append(corr / torch.sqrt(torch.tensor(D).float()))
        for s in range(2, S):
            fmap1_m = fmap1.permute(0, 3, 2, 1)
            fmap2_m = fmap2[:, s].permute(0, 3, 1, 2)
            corr = torch.matmul(fmap1_m, fmap2_m).permute(0, 2, 1, 3).unsqueeze(3).contiguous()
            corr_list.append(corr / torch.sqrt(torch.tensor(D).float()))
        return corr_list

class CorrBlock1D_Avg:

    def __init__(self, fmap1, fmap2, num_levels=4, radius=4, input_image_num=4):
        self.num_levels = num_levels
        self.radius = radius
        self.corr_pyramid = []
        self.input_image_num = input_image_num
        corr = CorrBlock1D.corr(fmap1, fmap2, input_image_num)
        kernel_2d = torch.tensor([[1, 2, 1], [2, 4, 2], [1, 2, 1]], dtype=torch.float32)
        kernel_2d /= kernel_2d.sum()
        kernel_2d = kernel_2d.view(1, 1, 3, 3)
        for j in range(len(corr)):
            (batch, h, w, _, L) = corr[j].shape
            kernel_2d = kernel_2d.to(corr[j].device)
            corr_temp = corr[j].reshape(batch * h * w, 1, 1, L)
            self.corr_pyramid.append(corr_temp)
            for i in range(self.num_levels - 1):
                corr_temp_hw = corr_temp.view(batch, h, w, 1, L).permute(0, 4, 3, 1, 2)
                corr_temp_hw = corr_temp_hw.reshape(batch * L, 1, h, w)
                corr_temp_hw = F.conv2d(corr_temp_hw, kernel_2d, padding=1)
                corr_temp = corr_temp_hw.reshape(batch, L, 1, h, w).permute(0, 3, 4, 2, 1).reshape(batch * h * w, 1, 1, L)
                corr_temp = F.avg_pool2d(corr_temp, [1, 2], stride=[1, 2])
                L = corr_temp.shape[-1]
                self.corr_pyramid.append(corr_temp)

    def __call__(self, coords, coords0):
        r = self.radius
        out_pyramid = []
        coords = coords[:, :1].permute(0, 2, 3, 1)
        coords0_tb = coords0[:, 1:].permute(0, 2, 3, 1)
        coords0 = coords0[:, :1].permute(0, 2, 3, 1)
        disp = coords - coords0
        (batch, h1, w1, _) = coords.shape
        for j in range(int(len(self.corr_pyramid) / self.num_levels)):
            for i in range(self.num_levels):
                corr = self.corr_pyramid[j * self.num_levels + i]
                dx = torch.linspace(-r, r, 2 * r + 1)
                dx = dx.view(2 * r + 1, 1).to(coords.device)
                if j == 0:
                    x0 = dx + (coords0 - disp).reshape(batch * h1 * w1, 1, 1, 1) / 2 ** i
                elif j == 1:
                    x0 = dx + coords.reshape(batch * h1 * w1, 1, 1, 1) / 2 ** i
                elif j == 2:
                    x0 = dx + (coords0_tb - disp).reshape(batch * h1 * w1, 1, 1, 1) / 2 ** i
                else:
                    x0 = dx + (coords0_tb + disp).reshape(batch * h1 * w1, 1, 1, 1) / 2 ** i
                y0 = torch.zeros_like(x0)
                coords_lvl = torch.cat([x0, y0], dim=-1)
                corr = bilinear_sampler(corr, coords_lvl)
                corr = corr.view(batch, h1, w1, -1)
                if j == 0 or j == 2:
                    corr = torch.flip(corr, dims=[3])
                out_pyramid.append(corr.permute(0, 3, 1, 2))
        out = torch.cat(out_pyramid, dim=1)
        return out.contiguous().float()

    @staticmethod
    def corr(fmap1, fmap2, input_image_num):
        if len(fmap1.shape) == 5:
            (B, S1, D, H1, W1) = fmap1.shape
            (_, S, _, H2, W2) = fmap2.shape
            corr_list = []
            for s in range(2):
                fmap1_m = fmap1[:, 0].permute(0, 2, 3, 1)
                fmap2_m = fmap2[:, s].permute(0, 2, 1, 3)
                corr = torch.matmul(fmap1_m, fmap2_m).unsqueeze(3).contiguous()
                corr_list.append(corr / torch.sqrt(torch.tensor(D).float()))
            for s in range(2, S):
                fmap1_m = fmap1[:, 1].permute(0, 3, 2, 1)
                fmap2_m = fmap2[:, s].permute(0, 3, 1, 2)
                corr = torch.matmul(fmap1_m, fmap2_m).permute(0, 2, 1, 3).unsqueeze(3).contiguous()
                corr_list.append(corr / torch.sqrt(torch.tensor(D).float()))
            return corr_list
        (B, D, H1, W1) = fmap1.shape
        (_, S, _, H2, W2) = fmap2.shape
        corr_list = []
        for s in range(2):
            fmap1_m = fmap1.permute(0, 2, 3, 1)
            fmap2_m = fmap2[:, s].permute(0, 2, 1, 3)
            corr = torch.matmul(fmap1_m, fmap2_m).unsqueeze(3).contiguous()
            corr_list.append(corr / torch.sqrt(torch.tensor(D).float()))
        for s in range(2, S):
            fmap1_m = fmap1.permute(0, 3, 2, 1)
            fmap2_m = fmap2[:, s].permute(0, 3, 1, 2)
            corr = torch.matmul(fmap1_m, fmap2_m).permute(0, 2, 1, 3).unsqueeze(3).contiguous()
            corr_list.append(corr / torch.sqrt(torch.tensor(D).float()))
        return corr_list

class CorrBlock1D_Avg_nopool:

    def __init__(self, fmap1, fmap2, num_levels=4, radius=4, input_image_num=4):
        self.num_levels = num_levels
        self.radius = radius
        self.corr_pyramid = []
        self.input_image_num = input_image_num
        corr = CorrBlock1D.corr(fmap1, fmap2, input_image_num)
        kernel_2d = torch.tensor([[1, 2, 1], [2, 4, 2], [1, 2, 1]], dtype=torch.float32)
        kernel_2d /= kernel_2d.sum()
        kernel_2d = kernel_2d.view(1, 1, 3, 3)
        for j in range(len(corr)):
            (batch, h, w, _, L) = corr[j].shape
            kernel_2d = kernel_2d.to(corr[j].device)
            corr_temp = corr[j].reshape(batch * h * w, 1, 1, L)
            self.corr_pyramid.append(corr_temp)
            for i in range(self.num_levels - 1):
                corr_temp_hw = corr_temp.view(batch, h, w, 1, L).permute(0, 4, 3, 1, 2)
                corr_temp_hw = corr_temp_hw.reshape(batch * L, 1, h, w)
                corr_temp_hw = F.conv2d(corr_temp_hw, kernel_2d, padding=1)
                corr_temp = corr_temp_hw.reshape(batch, L, 1, h, w).permute(0, 3, 4, 2, 1).reshape(batch * h * w, 1, 1, L)
                self.corr_pyramid.append(corr_temp)

    def __call__(self, coords, coords0):
        r = self.radius
        out_pyramid = []
        coords = coords[:, :1].permute(0, 2, 3, 1)
        coords0_tb = coords0[:, 1:].permute(0, 2, 3, 1)
        coords0 = coords0[:, :1].permute(0, 2, 3, 1)
        disp = coords - coords0
        (batch, h1, w1, _) = coords.shape
        for j in range(int(len(self.corr_pyramid) / self.num_levels)):
            for i in range(self.num_levels):
                corr = self.corr_pyramid[j * self.num_levels + i]
                dx = torch.linspace(-r, r, 2 * r + 1)
                dx = dx.view(2 * r + 1, 1).to(coords.device)
                if j == 0:
                    x0 = dx + (coords0 - disp).reshape(batch * h1 * w1, 1, 1, 1)
                elif j == 1:
                    x0 = dx + coords.reshape(batch * h1 * w1, 1, 1, 1)
                elif j == 2:
                    x0 = dx + (coords0_tb - disp).reshape(batch * h1 * w1, 1, 1, 1)
                else:
                    x0 = dx + (coords0_tb + disp).reshape(batch * h1 * w1, 1, 1, 1)
                y0 = torch.zeros_like(x0)
                coords_lvl = torch.cat([x0, y0], dim=-1)
                corr = bilinear_sampler(corr, coords_lvl)
                corr = corr.view(batch, h1, w1, -1)
                if j == 0 or j == 2:
                    corr = torch.flip(corr, dims=[3])
                out_pyramid.append(corr.permute(0, 3, 1, 2))
        out = torch.cat(out_pyramid, dim=1)
        return out.contiguous().float()

    @staticmethod
    def corr(fmap1, fmap2, input_image_num):
        if len(fmap1.shape) == 5:
            (B, S1, D, H1, W1) = fmap1.shape
            (_, S, _, H2, W2) = fmap2.shape
            corr_list = []
            for s in range(2):
                fmap1_m = fmap1[:, 0].permute(0, 2, 3, 1)
                fmap2_m = fmap2[:, s].permute(0, 2, 1, 3)
                corr = torch.matmul(fmap1_m, fmap2_m).unsqueeze(3).contiguous()
                corr_list.append(corr / torch.sqrt(torch.tensor(D).float()))
            for s in range(2, S):
                fmap1_m = fmap1[:, 1].permute(0, 3, 2, 1)
                fmap2_m = fmap2[:, s].permute(0, 3, 1, 2)
                corr = torch.matmul(fmap1_m, fmap2_m).permute(0, 2, 1, 3).unsqueeze(3).contiguous()
                corr_list.append(corr / torch.sqrt(torch.tensor(D).float()))
            return corr_list
        (B, D, H1, W1) = fmap1.shape
        (_, S, _, H2, W2) = fmap2.shape
        corr_list = []
        for s in range(2):
            fmap1_m = fmap1.permute(0, 2, 3, 1)
            fmap2_m = fmap2[:, s].permute(0, 2, 1, 3)
            corr = torch.matmul(fmap1_m, fmap2_m).unsqueeze(3).contiguous()
            corr_list.append(corr / torch.sqrt(torch.tensor(D).float()))
        for s in range(2, S):
            fmap1_m = fmap1.permute(0, 3, 2, 1)
            fmap2_m = fmap2[:, s].permute(0, 3, 1, 2)
            corr = torch.matmul(fmap1_m, fmap2_m).permute(0, 2, 1, 3).unsqueeze(3).contiguous()
            corr_list.append(corr / torch.sqrt(torch.tensor(D).float()))
        return corr_list
