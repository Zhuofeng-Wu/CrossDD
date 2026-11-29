# Metrics adapted from Google Research dual_pixels, Apache-2.0.
import numpy as np
import cv2
from scipy.stats import rankdata

def photometric_rmse(img1: np.ndarray, img2: np.ndarray, disp1to2: np.ndarray):
    (trg, src) = (img1, img2)
    (_coords_y, _coords_x) = np.indices(trg.shape[:2], dtype=np.float32)
    coords_x = _coords_x + disp1to2
    remapped_src = cv2.remap(src, coords_x, _coords_y, interpolation=cv2.INTER_LINEAR)
    return np.sqrt(np.mean(np.square(remapped_src.astype(np.float32) - trg.astype(np.float32))))
'\nFollowing metrics originally from Garg et al., ICCV 2019,\nhttps://github.com/google-research/google-research/blob/master/dual_pixels/eval/get_metrics.py\nunder Apache License, Version 2.0\n'

def affine_invariant_1_ICCV(Y: np.ndarray, Target: np.ndarray, confidence_map=None, irls_iters=5, eps=0.001):
    assert Y.shape == Target.shape
    if confidence_map is None:
        confidence_map = np.ones_like(Target)
    y = Y.ravel()
    t = Target.ravel()
    conf = confidence_map.ravel()
    w = np.ones_like(y, float)
    ones = np.ones_like(y, float)
    for _ in range(irls_iters):
        w_sqrt = np.sqrt(w * conf)
        WX = w_sqrt[:, None] * np.stack([y, ones], 1)
        Wt = w_sqrt * t
        b = np.linalg.lstsq(WX, Wt, rcond=None)[0]
        affine_y = y * b[0] + b[1]
        residual = np.abs(affine_y - t)
        w = 1 / np.maximum(eps, residual)
    if np.sum(conf) == 0:
        return (np.inf, b)
    ai1 = np.sum(conf * residual) / np.sum(conf)
    return (ai1, b)

def affine_invariant_2_ICCV(Y: np.ndarray, Target: np.ndarray, confidence_map=None, eps=0.001):
    assert Y.shape == Target.shape
    if confidence_map is None:
        confidence_map = np.ones_like(Target)
    y = Y.ravel()
    t = Target.ravel()
    conf = confidence_map.ravel()
    ones = np.ones_like(y, float)
    X = conf[:, None] * np.stack([y, ones], 1)
    t = conf * t
    b = np.linalg.lstsq(X, t, rcond=None)[0]
    affine_y = y * b[0] + b[1]
    residual_sq = np.minimum(np.square(affine_y - t), np.finfo(np.float32).max)
    if np.sum(conf) == 0:
        return (np.inf, b)
    ai2 = np.sqrt(np.sum(conf * residual_sq) / np.sum(conf))
    return (ai2, b)

def spearman_correlation_ICCV(X: np.ndarray, Y: np.ndarray, W=None):
    assert X.shape == Y.shape
    if W is None:
        W = np.ones_like(X)
    (x, y, w) = (X.ravel(), Y.ravel(), W.ravel())

    def _rescale_rank(z):
        return (z - len(z) // 2) / (len(z) // 2)
    rx = _rescale_rank(rankdata(x, method='dense'))
    ry = _rescale_rank(rankdata(y, method='dense'))

    def E(z):
        return np.sum(w * z) / np.sum(w)

    def _pearson_correlation(x, y):
        mu_x = E(x)
        mu_y = E(y)
        var_x = E(x * x) - mu_x * mu_x
        var_y = E(y * y) - mu_y * mu_y
        return (E(x * y) - mu_x * mu_y) / np.sqrt(var_x * var_y)
    return _pearson_correlation(rx, ry)

def compute_scale(Y, Target, mask=None, eps=1e-12):
    if mask is None:
        mask = np.ones_like(Y)
    num = (Y * Target * mask).sum()
    den = (Y ** 2 * mask).sum() + eps
    alpha = num / den
    return alpha

class Evaluator:

    def __init__(self, enabled_metrics=None):
        if enabled_metrics is None:
            enabled_metrics = ['epe', 'rmse', 'bads', 'ai1', 'ai2', 'si', 'sc']
        self.enabled_metrics = enabled_metrics
        self.metrics_data = {m: [] for m in enabled_metrics}

    @staticmethod
    def _as_bool_mask(mask, ref):
        if mask is None:
            return np.ones_like(ref, dtype=bool)
        m = np.asarray(mask)
        if m.dtype != bool:
            m = m > 0.5
        if m.shape != ref.shape:
            m = np.broadcast_to(m, ref.shape)
        return m

    @staticmethod
    def _masked_mean(x, m, eps=1e-12):
        denom = np.sum(m)
        if denom <= 0:
            return np.nan
        return np.sum(x[m]) / (denom + eps)

    def end_point_error(self, Y, Target, mask=None):
        if 'epe' not in self.enabled_metrics:
            return None
        Y = np.asarray(Y)
        Target = np.asarray(Target)
        m = self._as_bool_mask(mask, Y)
        epe = self._masked_mean(np.abs(Y - Target), m)
        self.metrics_data['epe'].append(epe)
        return epe

    def root_mean_squared_error(self, Y, Target, mask=None):
        if 'rmse' not in self.enabled_metrics:
            return None
        Y = np.asarray(Y)
        Target = np.asarray(Target)
        m = self._as_bool_mask(mask, Y)
        mse = self._masked_mean((Y - Target) ** 2, m)
        rmse = np.sqrt(mse) if np.isfinite(mse) else np.nan
        self.metrics_data['rmse'].append(rmse)
        return rmse

    def bad_pixel_metrics(self, Y, Target, mask=None, thresholds=None):
        if thresholds is None:
            thresholds = [0.005, 0.01, 0.05, 0.1, 0.5, 1.0]
        Y = np.asarray(Y)
        Target = np.asarray(Target)
        m = self._as_bool_mask(mask, Y)
        total = np.sum(m)
        if total <= 0:
            return {f'epe_bad_{th}': np.nan for th in thresholds}
        error = np.abs(Y - Target)
        metrics = {}
        for th in thresholds:
            bad = np.sum((error > th) & m)
            metrics[f'epe_bad_{th}'] = bad / float(total)
        return metrics

    def affine_invariant_1(self, Y, Target, confidence_map=None, irls_iters=5, eps=0.001):
        if 'ai1' in self.enabled_metrics:
            (ai1, b1) = affine_invariant_1_ICCV(Y, Target, confidence_map, irls_iters, eps)
            self.metrics_data['ai1'].append(ai1)
            self.metrics_data.setdefault('ai1-scale', []).append(b1[0])
            self.metrics_data.setdefault('ai1-bias', []).append(b1[1])
            return (ai1, b1)
        return (None, None)

    def affine_invariant_2(self, Y, Target, confidence_map=None, eps=0.001):
        if 'ai2' in self.enabled_metrics:
            (ai2, b2) = affine_invariant_2_ICCV(Y, Target, confidence_map, eps)
            self.metrics_data['ai2'].append(ai2)
            self.metrics_data.setdefault('ai2-scale', []).append(b2[0])
            self.metrics_data.setdefault('ai2-bias', []).append(b2[1])
            return (ai2, b2)
        return (None, None)

    def spearman_correlation(self, Y, Target, mask=None):
        if 'sc' not in self.enabled_metrics:
            return None
        Y = np.asarray(Y)
        Target = np.asarray(Target)
        m = self._as_bool_mask(mask, Y)
        if np.sum(m) < 2:
            sc = np.nan
        else:
            sc_raw = spearman_correlation_ICCV(Y[m], Target[m])
            sc = 1 - np.abs(sc_raw)
        self.metrics_data['sc'].append(sc)
        return sc

    def scale_invariant(self, Y, Target, mask=None):
        if mask is None:
            mask = np.ones_like(Y)
        if 'si' in self.enabled_metrics:
            alpha = compute_scale(Y, Target, mask)
            si = ((Target - alpha * Y) ** 2).mean()
            self.metrics_data['si'].append(si)
            self.metrics_data.setdefault('si-scale', []).append(alpha)
            return (si, alpha)
        return (None, None)
