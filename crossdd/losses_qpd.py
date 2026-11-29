import torch

def _build_valid_mask(valid, B, H, W, device):
    """Return bool mask [B,1,H,W]."""
    if valid is None:
        return torch.ones((B, 1, H, W), device=device, dtype=torch.bool)
    if valid.ndim == 3:
        valid = valid.unsqueeze(1)
    elif valid.ndim == 4 and valid.shape[1] == 3:
        valid = valid[:, :1]
    assert valid.shape == (B, 1, H, W), f'valid shape mismatch: {valid.shape} vs {(B, 1, H, W)}'
    return valid >= 0.5

def deblur_sequence_loss(sharp_preds, sharp_gt, valid=None, loss_type='charb', loss_gamma=0.9, eps=0.001, clamp01_for_metrics=True):
    """
    Sequence loss for deblur predictions.
    - loss_type: "l1" or "charb"
    - gamma-weighted over iterations (RAFT-style)
    - returns: (loss, metrics dict)
    """
    assert isinstance(sharp_preds, (list, tuple)) and len(sharp_preds) >= 1
    assert sharp_gt.ndim == 4 and sharp_gt.shape[1] == 3, f'sharp_gt expected [B,3,H,W], got {sharp_gt.shape}'
    (B, _, H, W) = sharp_gt.shape
    n_predictions = len(sharp_preds)
    valid_mask = _build_valid_mask(valid, B, H, W, device=sharp_gt.device)
    m3 = valid_mask.expand(-1, 3, -1, -1)
    if n_predictions > 1:
        adjusted_gamma = loss_gamma ** (15.0 / (n_predictions - 1))
    else:
        adjusted_gamma = 1.0
    loss_type = loss_type.lower()
    if loss_type not in ('l1', 'charb', 'charbonnier'):
        raise ValueError(f"Unknown loss_type={loss_type}, expect 'l1' or 'charb'.")
    total = 0.0
    for (i, sp) in enumerate(sharp_preds):
        assert sp.shape == sharp_gt.shape, f'pred shape mismatch: {sp.shape} vs {sharp_gt.shape}'
        assert not torch.isnan(sp).any() and (not torch.isinf(sp).any())
        i_weight = adjusted_gamma ** (n_predictions - i - 1)
        diff = (sp - sharp_gt)[m3]
        if loss_type == 'l1':
            i_loss = diff.abs().mean()
        else:
            i_loss = torch.sqrt(diff * diff + eps * eps).mean()
        total = total + i_weight * i_loss
    sp_last = sharp_preds[-1]
    if clamp01_for_metrics:
        sp_last_m = sp_last.clamp(0.0, 1.0)
        gt_m = sharp_gt.clamp(0.0, 1.0)
    else:
        sp_last_m = sp_last
        gt_m = sharp_gt
    diff_last = (sp_last_m - gt_m)[m3]
    l1 = diff_last.abs().mean()
    mse = (diff_last * diff_last).mean()
    psnr = -10.0 * torch.log10(mse + 1e-12)
    charb = torch.sqrt(diff_last * diff_last + eps * eps).mean()
    metrics = {'deblur_l1': l1.item(), 'deblur_psnr': psnr.item(), 'deblur_charb': charb.item(), 'deblur_mse': mse.item(), 'deblur_valid_frac': valid_mask.float().mean().item()}
    return (total, metrics)

def sequence_loss(flow_preds, flow_gt, valid, loss_gamma=0.9, max_flow=700):
    """ Loss function defined over sequence of flow predictions """
    (b, c, h, w) = flow_gt.shape
    n_predictions = len(flow_preds)
    assert n_predictions >= 1
    flow_loss = 0.0
    mag = torch.sum(flow_gt ** 2, dim=1).sqrt()
    valid = ((valid >= 0.5) & (mag < max_flow)).unsqueeze(1)
    assert valid.shape == flow_gt.shape, [valid.shape, flow_gt.shape]
    assert not torch.isinf(flow_gt[valid.bool()]).any()
    for i in range(n_predictions):
        assert not torch.isnan(flow_preds[i]).any() and (not torch.isinf(flow_preds[i]).any())
        adjusted_loss_gamma = loss_gamma ** (15 / (n_predictions - 1)) if n_predictions > 1 else 1.0
        i_weight = adjusted_loss_gamma ** (n_predictions - i - 1)
        fp = flow_preds[i]
        i_loss = (fp - flow_gt / 2).abs()
        assert i_loss.shape == valid.shape, [i_loss.shape, valid.shape, flow_gt.shape, flow_preds[i].shape]
        flow_loss += i_weight * i_loss[valid.bool()].mean()
    fp = flow_preds[-1]
    epe = torch.sum((fp - flow_gt / 2) ** 2, dim=1).sqrt()
    epe = epe.view(-1)[valid.view(-1)]
    metrics = {'epe': epe.mean().item(), '1px': (epe < 1).float().mean().item(), '3px': (epe < 3).float().mean().item(), '5px': (epe < 5).float().mean().item()}
    return (flow_loss, metrics)

def single_loss(flow_preds, flow_gt, valid, max_flow=700):
    """ Loss function defined over sequence of flow predictions """
    mag = torch.sum(flow_gt ** 2, dim=1).sqrt()
    valid = ((valid >= 0.5) & (mag < max_flow)).unsqueeze(1)
    assert valid.shape == flow_gt.shape, [valid.shape, flow_gt.shape]
    assert not torch.isinf(flow_gt[valid.bool()]).any()
    fp = flow_preds
    flow_loss = (flow_preds - flow_gt / 2).abs()[valid.bool()].mean()
    fp = flow_preds
    epe = torch.sum((fp - flow_gt / 2) ** 2, dim=1).sqrt()
    epe = epe.view(-1)[valid.view(-1)]
    metrics = {'epe': epe.mean().item(), '1px': (epe < 1).float().mean().item(), '3px': (epe < 3).float().mean().item(), '5px': (epe < 5).float().mean().item()}
    return (flow_loss, metrics)
