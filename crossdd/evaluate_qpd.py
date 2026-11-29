import os
import numpy as np
import torch
from tqdm import tqdm
from matplotlib import pyplot as plt
from skimage.metrics import structural_similarity as ssim
from crossdd.metrics import Evaluator
autocast = torch.cuda.amp.autocast

@torch.no_grad()
def validate_QPD(model, val_loader, datatype: str='dual', iters: int=32, input_norm_mode: str='m11', sharp_output_norm: str='m11', mixed_prec: bool=False, save_result: bool=False, val_save_skip: int=1, save_path: str='result/train', max_disp_vis: float=100.0, eps_psnr: float=1e-12, charb_eps: float=0.001):
    model.eval()
    eval_est = Evaluator()
    os.makedirs(save_path, exist_ok=True)
    disparity_txt_path = os.path.join(save_path, 'metrics_disparity_per_sample.txt')
    deblur_txt_path = os.path.join(save_path, 'metrics_deblur_per_sample.txt')
    with open(disparity_txt_path, 'w', encoding='utf-8') as f:
        f.write('==== Per-sample Disparity Metrics ====\n')
    with open(deblur_txt_path, 'w', encoding='utf-8') as f:
        f.write('==== Per-sample Deblur Metrics ====\n')
    (epe_list, rmse_list, bads_list) = ([], [], [])
    (ai1_list, ai2_list, si_list) = ([], [], [])
    (deblur_l1_list, deblur_mse_list, deblur_psnr_list, deblur_ssim_list) = ([], [], [], [])

    def to_uint8_img01(x):
        x = x.detach().float().cpu()
        if x.max().item() <= 1.5:
            x = x * 255.0
        x = x.clamp(0, 255).byte()
        return x.permute(1, 2, 0).numpy()

    def ensure_mask_1chw(valid, H, W):
        if valid is None:
            return None
        if valid.ndim == 3:
            valid = valid.unsqueeze(1)
        assert valid.ndim == 4 and valid.shape[2] == H and (valid.shape[3] == W)
        return valid
    if save_result:
        result_dir = save_path
        os.makedirs(result_dir, exist_ok=True)
    for (i_batch, data_blob) in enumerate(tqdm(val_loader)):
        if val_save_skip > 1 and i_batch % val_save_skip != 0:
            continue
        center = data_blob['center'].cuda() / 255.0
        lrtb_list = data_blob['lrtb_list'].cuda() / 255.0
        disp_gt = data_blob['disp'].cuda()
        valid_gt = data_blob['disp_valid'].cuda()
        sharp_gt = data_blob['AiF'].cuda() / 255.0
        if input_norm_mode == 'm11':
            center = center * 2.0 - 1.0
            lrtb_list = lrtb_list * 2.0 - 1.0
        (B, _, H, W) = center.shape
        valid_gt = ensure_mask_1chw(valid_gt, H, W)
        if datatype == 'dual':
            concat_lr = torch.cat([lrtb_list[:, 0], lrtb_list[:, 1]], dim=0).contiguous()
        elif datatype == 'quad':
            concat_lr = torch.cat([lrtb_list[:, 0], lrtb_list[:, 1], lrtb_list[:, 2], lrtb_list[:, 3]], dim=0).contiguous()
        else:
            raise ValueError(f'Unsupported datatype: {datatype}')
        with autocast(enabled=mixed_prec):
            (flow_low, sharp_low, flow_pr, sharp_pr) = model(center, concat_lr, iters=iters, test_mode=True)
        flow_pr_np = flow_pr.detach().float().cpu().numpy()
        disp_gt_np = disp_gt.detach().float().cpu().numpy()
        disp_gt_np = disp_gt_np / 2.0
        assert flow_pr_np.shape == disp_gt_np.shape, (flow_pr_np.shape, disp_gt_np.shape)
        epe = eval_est.end_point_error(flow_pr_np, disp_gt_np)
        rmse = eval_est.root_mean_squared_error(flow_pr_np, disp_gt_np)
        bads = eval_est.bad_pixel_metrics(flow_pr_np, disp_gt_np)
        (est_ai1, est_b1) = eval_est.affine_invariant_1(flow_pr_np, disp_gt_np)
        (est_ai2, est_b2) = eval_est.affine_invariant_2(flow_pr_np, disp_gt_np)
        (si, alpha) = eval_est.scale_invariant(flow_pr_np, disp_gt_np)
        epe_list.append(epe)
        rmse_list.append(rmse)
        bads_list.append(bads)
        ai1_list.append(est_ai1)
        ai2_list.append(est_ai2)
        si_list.append(si)
        bad_str = ', '.join([f'{k}: {v:.6f}' for (k, v) in bads.items()])
        with open(disparity_txt_path, 'a', encoding='utf-8') as f:
            f.write(f'[{i_batch:05d}] EPE: {epe:.6f}, RMSE: {rmse:.6f}, AI1: {est_ai1:.6f}, AI2: {est_ai2:.6f}, SI: {si:.6f}, {bad_str}\n')
        if valid_gt is not None:
            valid_np = valid_gt.detach().float().cpu().numpy()
            if valid_np.ndim == 3:
                valid_np = valid_np[:, None, ...]
            vis_mask = (valid_np > 0.5) & (disp_gt_np < max_disp_vis)
        else:
            vis_mask = disp_gt_np < max_disp_vis
        if sharp_gt is not None and sharp_pr is not None:
            if isinstance(sharp_pr, (list, tuple)):
                sp = sharp_pr[-1].detach().float()
            else:
                sp = sharp_pr.detach().float()
            if sharp_output_norm == 'm11':
                sp = (sp + 1.0) / 2.0
            gt = sharp_gt.detach().float()
            sp = sp.clamp(0.0, 1.0)
            if gt.max().item() > 1.5:
                gt = (gt / 255.0).clamp(0.0, 1.0)
            else:
                gt = gt.clamp(0.0, 1.0)
            diff = sp - gt
            l1 = diff.abs().mean().item()
            mse = (diff * diff).mean().item()
            psnr = float(-10.0 * np.log10(mse + eps_psnr))
            ssim_val = ssim(sp[0].cpu().numpy().transpose(1, 2, 0), gt[0].cpu().numpy().transpose(1, 2, 0), data_range=1.0, channel_axis=2)
            deblur_l1_list.append(l1)
            deblur_mse_list.append(mse)
            deblur_psnr_list.append(psnr)
            deblur_ssim_list.append(ssim_val)
            with open(deblur_txt_path, 'a', encoding='utf-8') as f:
                f.write(f'[{i_batch:05d}] MAE: {l1:.6f}, MSE: {mse:.6f}, PSNR: {psnr:.6f}, SSIM: {ssim_val:.6f}\n')
        if save_result:
            pth_name = f'{i_batch}'
            disp_path = os.path.join(result_dir, f'{pth_name}_disp.png')
            gt_path = os.path.join(result_dir, f'{pth_name}_gt.png')
            disp_npy_path = os.path.join(result_dir, f'{pth_name}_disp.npy')
            gt_npy_path = os.path.join(result_dir, f'{pth_name}_gt.npy')
            src_path = os.path.join(result_dir, f'{pth_name}_center.png')
            epe_path = os.path.join(result_dir, f'{pth_name}_epe.png')
            np.save(disp_npy_path, flow_pr_np)
            np.save(gt_npy_path, disp_gt_np)
            gt_valid = disp_gt_np[vis_mask]
            if gt_valid.size > 0:
                vmargin = 0.1
                vrng = gt_valid.max() - gt_valid.min()
                vmin = gt_valid.min() - vrng * vmargin
                vmax = gt_valid.max() + vrng * vmargin
            else:
                (vmin, vmax) = (None, None)
            plt.imsave(disp_path, flow_pr_np.squeeze(), cmap='jet', vmin=vmin, vmax=vmax)
            disp_gt_plot = np.where(vis_mask, disp_gt_np, -1000.0)
            plt.imsave(gt_path, disp_gt_plot.squeeze(), cmap='jet', vmin=vmin, vmax=vmax)
            if input_norm_mode == 'm11':
                center = (center + 1.0) / 2.0
            plt.imsave(src_path, to_uint8_img01(center[0]))
            flow_pr_masked = np.where(vis_mask, flow_pr_np, 0.0)
            disp_gt_masked = np.where(vis_mask, disp_gt_np, 0.0)
            err = np.abs(flow_pr_masked.squeeze() - disp_gt_masked.squeeze())
            if gt_valid.size > 0:
                vmax_err = (gt_valid.max() - gt_valid.min()) * 0.7
            else:
                vmax_err = None
            plt.imsave(epe_path, err, cmap='jet', vmin=0.0, vmax=vmax_err)
            if sharp_gt is not None and sharp_pr is not None:
                sharp_pred_path = os.path.join(result_dir, f'{pth_name}_sharp_pred.png')
                sharp_gt_path = os.path.join(result_dir, f'{pth_name}_sharp_gt.png')
                sharp_err_path = os.path.join(result_dir, f'{pth_name}_sharp_err.png')
                if isinstance(sharp_pr, (list, tuple)):
                    spv = sharp_pr[-1]
                else:
                    spv = sharp_pr
                if sharp_output_norm == 'm11':
                    spv = (spv + 1.0) / 2.0
                sp0 = spv[0].detach().float().clamp(0.0, 1.0).cpu().numpy()
                gt0 = sharp_gt[0].detach().float().cpu().numpy()
                if gt0.max() > 1.5:
                    gt0 = np.clip(gt0 / 255.0, 0.0, 1.0)
                plt.imsave(sharp_pred_path, sp0.transpose(1, 2, 0))
                plt.imsave(sharp_gt_path, gt0.transpose(1, 2, 0))
                serr = np.abs(sp0 - gt0).mean(axis=0)
                plt.imsave(sharp_err_path, serr, cmap='jet')
    avg_epe = float(np.mean(epe_list)) if len(epe_list) else float('nan')
    avg_rmse = float(np.mean(rmse_list)) if len(rmse_list) else float('nan')
    avg_bads = {}
    if len(bads_list):
        for key in bads_list[0].keys():
            avg_bads[key] = float(np.mean([d[key] for d in bads_list]))
    avg_ai1 = float(np.mean(ai1_list)) if len(ai1_list) else float('nan')
    avg_ai2 = float(np.mean(ai2_list)) if len(ai2_list) else float('nan')
    avg_si = float(np.mean(si_list)) if len(si_list) else float('nan')
    print('==== Validation Metrics ====')
    print(f'EPE:  {avg_epe:.4f}, RMSE: {avg_rmse:.4f}')
    if avg_bads:
        print(', '.join([f'{k}: {v:.4f}' for (k, v) in avg_bads.items()]))
    print(f'AI1:  {avg_ai1:.4f}, AI2:  {avg_ai2:.4f}, SI:   {avg_si:.4f}')
    with open(disparity_txt_path, 'a', encoding='utf-8') as f:
        f.write('\n==== Average Disparity Metrics ====\n')
        f.write(f'EPE: {avg_epe:.6f}, RMSE: {avg_rmse:.6f}\n')
        if avg_bads:
            f.write(', '.join([f'{k}: {v:.6f}' for (k, v) in avg_bads.items()]) + '\n')
        f.write(f'AI1: {avg_ai1:.6f}, AI2: {avg_ai2:.6f}, SI: {avg_si:.6f}\n')
    result = {'epe': avg_epe, 'rmse': avg_rmse, **{f'bads/{k}': v for (k, v) in avg_bads.items()}, 'ai1': avg_ai1, 'ai2': avg_ai2, 'si': avg_si}
    if len(deblur_l1_list) > 0:
        result.update({'deblur/l1': float(np.mean(deblur_l1_list)), 'deblur/mse': float(np.mean(deblur_mse_list)), 'deblur/psnr': float(np.mean(deblur_psnr_list)), 'deblur/ssim': float(np.mean(deblur_ssim_list))})
        print('==== Deblur Metrics ====')
        print(f"L1: {result['deblur/l1']:.6f}, MSE: {result['deblur/mse']:.6f}, PSNR: {result['deblur/psnr']:.3f}, SSIM: {result['deblur/ssim']:.6f}")
        with open(deblur_txt_path, 'a', encoding='utf-8') as f:
            f.write('\n==== Average Deblur Metrics ====\n')
            f.write(f"MAE: {result['deblur/l1']:.6f}, MSE: {result['deblur/mse']:.6f}, PSNR: {result['deblur/psnr']:.6f}, SSIM: {result['deblur/ssim']:.6f}\n")
    return result
