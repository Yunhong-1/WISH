"""CT image, ROI, tumor enhancement and segmentation metrics.

Volumes are float32 arrays in depth-height-width order. Image metrics use
[-1, 1]; lesion attenuation and high-attenuation overlap use supplied HU. No model inference.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

_LPIPS_MODEL = None


def get_lpips_model(device: torch.device) -> Any:
    """Load AlexNet LPIPS. Its pretrained feature weights are external assets."""
    global _LPIPS_MODEL
    if _LPIPS_MODEL is None:
        import lpips
        _LPIPS_MODEL = lpips.LPIPS(net="alex", verbose=False).eval()
    return _LPIPS_MODEL.to(device)


# Only these endpoints may be aggregated as manuscript metrics.
CASE_METRICS = ("lpips", "abs_hu_bias", "lipiodol_dice", "lipiodol_iou",
                "seg_dice", "seg_iou", "seg_abs_rvd")
ROI_METRICS = ("roi_diff_ssim", "roi_lpips")

def bbox_from_mask(mask: np.ndarray, pad: int, shape: Tuple[int, int, int]) -> Optional[Tuple[slice, slice, slice]]:
    idx = np.argwhere(np.asarray(mask) > 0)
    if idx.size == 0:
        return None
    starts = np.maximum(idx.min(axis=0) - int(pad), 0)
    stops = np.minimum(idx.max(axis=0) + int(pad) + 1, np.asarray(shape))
    return tuple(slice(int(starts[i]), int(stops[i])) for i in range(3))  # type: ignore[return-value]

def gaussian_kernel(window_size: int, sigma: float, device: torch.device) -> torch.Tensor:
    coords = torch.arange(window_size, device=device, dtype=torch.float32) - window_size // 2
    g = torch.exp(-(coords**2) / (2 * sigma**2))
    g = g / g.sum()
    return torch.outer(g, g)[None, None]

@torch.no_grad()
def ssim_2d_batch_np(
    x_np: np.ndarray,
    y_np: np.ndarray,
    data_range: float,
    device: torch.device,
    window_size: int = 11,
    sigma: float = 1.5,
    batch_size: int = 24,
) -> float:
    k = gaussian_kernel(window_size, sigma, device=device)
    pad = window_size // 2
    scores = []
    n = int(x_np.shape[0])
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        x = torch.from_numpy(np.ascontiguousarray(x_np[start:end]))[:, None].to(device=device, dtype=torch.float32)
        y = torch.from_numpy(np.ascontiguousarray(y_np[start:end]))[:, None].to(device=device, dtype=torch.float32)
        mu_x = F.conv2d(x, k, padding=pad)
        mu_y = F.conv2d(y, k, padding=pad)
        mu_x2 = mu_x * mu_x
        mu_y2 = mu_y * mu_y
        mu_xy = mu_x * mu_y
        sigma_x2 = F.conv2d(x * x, k, padding=pad) - mu_x2
        sigma_y2 = F.conv2d(y * y, k, padding=pad) - mu_y2
        sigma_xy = F.conv2d(x * y, k, padding=pad) - mu_xy
        c1 = (0.01 * data_range) ** 2
        c2 = (0.03 * data_range) ** 2
        ssim_map = ((2 * mu_xy + c1) * (2 * sigma_xy + c2)) / (
            (mu_x2 + mu_y2 + c1) * (sigma_x2 + sigma_y2 + c2) + 1e-12
        )
        scores.extend(ssim_map.mean(dim=(1, 2, 3)).cpu().tolist())
    return float(np.mean(scores)) if scores else float("nan")

def dice_iou_rvd(pred_mask, gt_mask, eps=1e-8):
    p, g = np.asarray(pred_mask) > 0, np.asarray(gt_mask) > 0
    inter = int(np.count_nonzero(p & g))
    pv, gv = int(p.sum()), int(g.sum())
    return {
        "dice": (2 * inter + eps) / (pv + gv + eps),
        "iou": (inter + eps) / (pv + gv - inter + eps),
        "abs_rvd": abs(pv - gv) / gv if gv else float("nan"),
    }


def lesion_metrics(gt_hu, pred_hu, post_mask, threshold):
    """Use the observed post-treatment lesion for both CTs, not the SAM prediction."""
    mask = np.asarray(post_mask) > 0
    if not mask.any():
        return dict.fromkeys(("abs_hu_bias", "lipiodol_dice", "lipiodol_iou"), float("nan"))
    gt, pred = gt_hu[mask], pred_hu[mask]
    overlap = dice_iou_rvd(pred >= threshold, gt >= threshold)
    return {"abs_hu_bias": float(abs(pred.mean(dtype=np.float64) - gt.mean(dtype=np.float64))),
            "lipiodol_dice": overlap["dice"], "lipiodol_iou": overlap["iou"]}


def resize_crop_for_lpips(vol: np.ndarray, min_hw: int) -> np.ndarray:
    d, h, w = vol.shape
    out_h = max(h, int(min_hw))
    out_w = max(w, int(min_hw))
    if out_h == h and out_w == w:
        return vol
    x = torch.from_numpy(np.ascontiguousarray(vol))[None, None].float()
    y = F.interpolate(x, size=(d, out_h, out_w), mode="trilinear", align_corners=False)
    return y[0, 0].cpu().numpy().astype(np.float32, copy=False)

def roi_metrics(pre, gt, pred, pre_mask, device, compute_lpips, pad):
    """Identical padded pretreatment bounding box for all three volumes."""
    box = bbox_from_mask(pre_mask, pad, pre.shape)
    if box is None:
        return dict.fromkeys(ROI_METRICS if compute_lpips else ("roi_diff_ssim",), float("nan"))
    pre, gt, pred = pre[box], gt[box], pred[box]
    # Normalized intensities span [-1, 1]; signed change maps span [-2, 2].
    result = {"roi_diff_ssim": ssim_2d_batch_np(pred - pre, gt - pre, 4., device)}
    if compute_lpips:
        result["roi_lpips"] = metric_lpips_volume(
            resize_crop_for_lpips(pred, 64), resize_crop_for_lpips(gt, 64), device)
    return result


@torch.no_grad()
def metric_lpips_volume(
    pred: np.ndarray,
    gt: np.ndarray,
    device: torch.device,
    stride: int = 1,
    batch_size: int = 8,
) -> float:
    model = get_lpips_model(device)
    idxs = list(range(0, pred.shape[0], max(1, int(stride))))
    scores: List[float] = []
    for start in range(0, len(idxs), batch_size):
        chunk = idxs[start : start + batch_size]
        p = torch.from_numpy(np.ascontiguousarray(pred[chunk]))[:, None].expand(-1, 3, -1, -1)
        g = torch.from_numpy(np.ascontiguousarray(gt[chunk]))[:, None].expand(-1, 3, -1, -1)
        p = p.to(device=device, dtype=torch.float32)
        g = g.to(device=device, dtype=torch.float32)
        scores.extend(float(v) for v in model(p, g).detach().flatten().cpu().tolist())
    return float(np.mean(scores)) if scores else float("nan")

def normalize_01(slice_2d: np.ndarray, b_min: float = -1.0, b_max: float = 1.0) -> np.ndarray:
    x = np.clip(slice_2d, b_min, b_max)
    return (x - b_min) / max(b_max - b_min, 1e-8)

def gray_rgb_uint8(slice_2d: np.ndarray, b_min: float = -1.0, b_max: float = 1.0) -> np.ndarray:
    x = normalize_01(slice_2d, b_min=b_min, b_max=b_max)
    u = np.round(x * 255.0).astype(np.uint8)
    return np.stack([u, u, u], axis=-1)

def fid_slice_indices(gt: np.ndarray, pre: np.ndarray, num_slices: int) -> List[int]:
    d = int(gt.shape[0])
    n = max(1, min(int(num_slices), d))
    content = np.abs(gt).mean(axis=(1, 2)) + np.abs(gt - pre).mean(axis=(1, 2))
    valid = np.flatnonzero(content > max(float(np.max(content)) * 0.01, 1e-8))
    if valid.size == 0:
        valid = np.arange(d)
    idx = np.linspace(0, valid.size - 1, num=min(n, valid.size), dtype=int)
    return [int(valid[i]) for i in idx]

def roi_slice_indices(roi_mask: np.ndarray, num_slices: int) -> List[int]:
    score = (np.asarray(roi_mask) > 0).sum(axis=(1, 2))
    valid = np.flatnonzero(score > 0)
    if valid.size == 0:
        return []
    n = max(1, min(int(num_slices), int(valid.size)))
    idx = np.linspace(0, valid.size - 1, num=n, dtype=int)
    return [int(valid[i]) for i in idx]

def crop_2d_to_mask_bbox(img: np.ndarray, mask: np.ndarray, pad: int) -> Optional[np.ndarray]:
    idx = np.argwhere(np.asarray(mask) > 0)
    if idx.size == 0:
        return None
    h, w = img.shape
    y0, x0 = np.maximum(idx.min(axis=0) - int(pad), 0)
    y1, x1 = np.minimum(idx.max(axis=0) + int(pad) + 1, np.asarray([h, w]))
    return np.ascontiguousarray(img[int(y0) : int(y1), int(x0) : int(x1)])

def slice_to_resized_rgb_uint8(slice_2d: np.ndarray, size: int, b_min: float, b_max: float) -> np.ndarray:
    img = Image.fromarray(gray_rgb_uint8(slice_2d, b_min=b_min, b_max=b_max))
    if size > 0 and img.size != (size, size):
        img = img.resize((int(size), int(size)), resample=Image.BILINEAR)
    return np.asarray(img)
