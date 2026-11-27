"""TD-SAM inference with the single Fact-TT/SIFA adapter used in evaluation."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

def extract_5slice_windows_from_dhw(
    vol_dhw: np.ndarray,
    stride: int,
    rotate_k: int,
    flip_axis: int,
) -> List[Tuple[int, np.ndarray]]:
    d, _, _ = vol_dhw.shape
    if d < 5:
        return []
    pad = np.concatenate((vol_dhw[0:1], vol_dhw[0:1], vol_dhw, vol_dhw[-1:], vol_dhw[-1:]), axis=0)
    out = []
    for i in range(2, pad.shape[0] - 2, max(1, int(stride))):
        z_orig = i - 2
        slice_5 = np.transpose(pad[i - 2 : i + 3], (1, 2, 0))
        slice_5 = np.flip(np.rot90(slice_5, k=rotate_k, axes=(0, 1)), axis=flip_axis)
        out.append((z_orig, np.ascontiguousarray(slice_5.astype(np.float32))))
    return out

def inverse_window_orientation_dhw(pred_dhw_transformed: np.ndarray, rotate_k: int, flip_axis: int) -> np.ndarray:
    hwd = np.moveaxis(pred_dhw_transformed.astype(np.float32), 0, -1)
    hwd = np.rot90(np.flip(hwd, axis=flip_axis), k=-rotate_k, axes=(0, 1))
    return np.ascontiguousarray(np.moveaxis(hwd, -1, 0))

def preprocess_slice_for_sam(
    slice_5: np.ndarray,
    hu_min: float,
    hu_max: float,
    data_mean: float,
    data_std: float,
) -> np.ndarray:
    x = np.clip(slice_5, hu_min, hu_max)
    x = (x - hu_min) / max(hu_max - hu_min, 1e-8) * 255.0
    x = (x.astype(np.float32) - data_mean) / max(data_std, 1e-8)
    x = (x - x.min()) / (x.max() - x.min() + 1e-8)
    return x.astype(np.float32)

@torch.no_grad()
def segment_volume_with_sam(
    vol_hu_dhw: np.ndarray,
    net: Any,
    num_classes: int,
    multimask_output: bool,
    img_size: int,
    device: str,
    hu_min: float,
    hu_max: float,
    data_mean: float,
    data_std: float,
    stride: int,
    rotate_k: int,
    flip_axis: int,
) -> np.ndarray:
    windows = extract_5slice_windows_from_dhw(vol_hu_dhw, stride=stride, rotate_k=rotate_k, flip_axis=flip_axis)
    if not windows:
        raise ValueError(f"Volume has too few slices for SAM: {vol_hu_dhw.shape}")

    d = vol_hu_dhw.shape[0]
    h_t, w_t = windows[0][1].shape[:2]
    probability = np.zeros((d, h_t, w_t, num_classes + 1), dtype=np.float32)
    probability = np.concatenate((probability[0:1], probability[0:1], probability, probability[-1:], probability[-1:]), axis=0)

    net.eval()
    for ind, slice_5 in windows:
        slice_5 = preprocess_slice_for_sam(slice_5, hu_min=hu_min, hu_max=hu_max, data_mean=data_mean, data_std=data_std)
        x, y = slice_5.shape[:2]
        inputs = torch.from_numpy(slice_5).float().to(device)
        inputs = inputs.permute(2, 0, 1).unsqueeze(0)
        if x != img_size or y != img_size:
            inputs = F.interpolate(inputs, size=(img_size, img_size), mode="bilinear", align_corners=False)
        inputs = inputs.unsqueeze(2)
        inputs = torch.cat((inputs, inputs, inputs), dim=2)

        outputs = net(inputs, multimask_output, img_size)
        logits = outputs["masks"]
        if logits.ndim != 4 or logits.shape[:2] != (5, num_classes + 1) or not torch.isfinite(logits).all():
            raise ValueError("TD-SAM must return finite class logits for all five slices")
        out_pred = torch.softmax(logits, dim=1)
        if x != out_pred.shape[2] or y != out_pred.shape[3]:
            out_pred = F.interpolate(out_pred, size=(x, y), mode="bilinear", align_corners=False)
        out_pred_np = torch.permute(out_pred, (0, 2, 3, 1)).detach().cpu().numpy()
        probability[ind : ind + 5] += out_pred_np

    # All classes have the same overlap count at a voxel, so sums and means give the same argmax.
    prediction_t = np.argmax(probability, axis=-1)[2:-2].astype(np.uint8)
    prediction = inverse_window_orientation_dhw(prediction_t, rotate_k=rotate_k, flip_axis=flip_axis)
    return prediction.astype(np.uint8)


def load_model(base_checkpoint, adapter_checkpoint, device, rank=128):
    device = torch.device(device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise ValueError("TD-SAM requires a CUDA device and its compiled _ext module")
    for path in (base_checkpoint, adapter_checkpoint):
        if not Path(path).is_file():
            raise FileNotFoundError(path)
    vendor = Path(__file__).resolve().parent / "tdsam"
    sys.path.insert(0, str(vendor))
    sys.path.insert(0, str(vendor / "cuda"))
    torch.cuda.set_device(device)
    from segment_anything import sam_model_registry
    from adapter import Fact_tt_Sam
    torch.manual_seed(0)
    np.random.seed(0)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    sam, _ = sam_model_registry["vit_b"](
        image_size=512, num_classes=1, checkpoint=str(base_checkpoint),
        pixel_mean=[0., 0., 0.], pixel_std=[1., 1., 1.])
    model = Fact_tt_Sam(sam, rank, s=1.)
    model.load_parameters(str(adapter_checkpoint))
    return model.to(device).eval()


def predict(hu_dhw, model, device):
    return segment_volume_with_sam(
        hu_dhw, model, num_classes=1, multimask_output=False, img_size=512,
        device=str(device), hu_min=-200., hu_max=250.,
        data_mean=50.21997497685108, data_std=68.47153712416372,
        stride=1, rotate_k=1, flip_axis=1)
