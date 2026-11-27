import os
import sys
import math
from collections.abc import Mapping
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DINO_REPO_PATH = os.environ.get("WISH_DINO_REPO", "dinov3")
if DINO_REPO_PATH not in sys.path:
    sys.path.append(DINO_REPO_PATH)


def crop_tumor_roi_and_bbox(pre_vol, post_vol, mask_vol, margin=5):
    """Crop both time points to the same pretreatment lesion bounding box."""
    original_ndim = mask_vol.ndim
    
    pre_3d = pre_vol.squeeze()
    post_3d = post_vol.squeeze()
    mask_3d = mask_vol.squeeze()

    coords = torch.where(mask_3d > 0.5)
    
    if len(coords[0]) == 0: 
        return None, None, None, None

    D, H, W = pre_3d.shape
    z_min = max(0, coords[0].min().item() - margin)
    z_max = min(D, coords[0].max().item() + margin + 1)
    
    y_min = max(0, coords[1].min().item() - margin)
    y_max = min(H, coords[1].max().item() + margin + 1)
    
    x_min = max(0, coords[2].min().item() - margin)
    x_max = min(W, coords[2].max().item() + margin + 1)

    crop_pre = pre_3d[z_min:z_max, y_min:y_max, x_min:x_max]
    crop_post = post_3d[z_min:z_max, y_min:y_max, x_min:x_max]
    crop_mask = mask_3d[z_min:z_max, y_min:y_max, x_min:x_max]

    if original_ndim == 5:
        crop_pre = crop_pre.unsqueeze(0).unsqueeze(0)
        crop_post = crop_post.unsqueeze(0).unsqueeze(0)
        crop_mask = crop_mask.unsqueeze(0).unsqueeze(0)
    elif original_ndim == 4:
        crop_pre = crop_pre.unsqueeze(0)
        crop_post = crop_post.unsqueeze(0)
        crop_mask = crop_mask.unsqueeze(0)

    bbox = (z_min, z_max, y_min, y_max, x_min, x_max)

    return crop_pre, crop_post, crop_mask, bbox


def load_dino_backbone(backbone, path):
    """Only freeze a ViT whose complete parameter and buffer state was loaded."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    while isinstance(state, Mapping):
        wrappers = [key for key in ("model", "state_dict") if key in state]
        if not wrappers:
            break
        if len(wrappers) != 1:
            raise ValueError(f"Ambiguous DINO checkpoint wrappers in {path}: {wrappers}")
        state = state[wrappers[0]]
    if not isinstance(state, Mapping) or not state or not all(isinstance(k, str) for k in state):
        raise ValueError(f"Expected a nonempty DINO backbone state dict in {path}")

    expected = backbone.state_dict()
    while state.keys() != expected.keys():
        prefix = next((p for p in ("module.", "backbone.") if all(k.startswith(p) for k in state)), None)
        if prefix is None:
            break
        state = {k[len(prefix):]: v for k, v in state.items()}
    missing = sorted(expected.keys() - state.keys())
    extra = sorted(state.keys() - expected.keys())
    invalid = sorted(k for k in expected.keys() & state.keys()
                     if not torch.is_tensor(state[k]) or state[k].shape != expected[k].shape)
    if missing or extra or invalid:
        raise ValueError(
            f"DINO backbone mismatch in {path}: missing={len(missing)} {missing[:4]}, "
            f"unexpected={len(extra)} {extra[:4]}, incompatible shape/type={len(invalid)} {invalid[:4]}. "
            "Use a complete dinov3_vith16plus backbone checkpoint."
        )
    backbone.load_state_dict(state, strict=True)
    return len(expected)


class CTDinoExtractor(nn.Module):
    """Extract slice-wise DINO features after square padding to preserve aspect ratio."""
    def __init__(self, pth_path, repo_path=DINO_REPO_PATH, device="cuda"):
        super().__init__()
        self.device = device
        self.img_size = 224
        
        self.backbone = torch.hub.load(repo_path, 'dinov3_vith16plus', source='local', pretrained=False)
        
        matched = load_dino_backbone(self.backbone, pth_path)
        print(f"[DINO] Loaded all {matched} ViT-H/16+ state entries.")
        
        self.backbone.to(self.device)
        self.backbone.eval()
        for p in self.backbone.parameters():
            p.requires_grad = False

    @torch.no_grad()
    def forward(self, ct_volume):
        """Return a spatial feature grid for each CT slice."""
        B, C, D, H, W = ct_volume.shape
        assert C == 1, f"Expected single-channel CT; got {C} channels"

        slices = ct_volume.permute(0, 2, 1, 3, 4).reshape(B * D, 1, H, W)
        
        max_dim = max(H, W)
        pad_h = max_dim - H
        pad_w = max_dim - W
        
        pad_top = pad_h // 2
        pad_bottom = pad_h - pad_top
        pad_left = pad_w // 2
        pad_right = pad_w - pad_left
        
        slices_padded = F.pad(slices, (pad_left, pad_right, pad_top, pad_bottom), value=-1.0)
        
        slices_resized = F.interpolate(slices_padded, size=(self.img_size, self.img_size), mode='bicubic', align_corners=False)
        
        slices_3ch = slices_resized.expand(-1, 3, -1, -1)
        
        if hasattr(self.backbone, 'forward_features'):
            features_dict = self.backbone.forward_features(slices_3ch)
            patch_tokens = features_dict.get('x_norm_patchtokens', features_dict.get('patch_tokens'))
        else:
            patch_tokens = self.backbone.get_intermediate_layers(slices_3ch, n=1)[0]
            
        _, N, C_z = patch_tokens.shape
        
        grid_size = int(math.sqrt(N))
        if grid_size * grid_size != N:
            num_spatial = int(math.sqrt(N))**2
            patch_tokens = patch_tokens[:, -num_spatial:, :]
            grid_size = int(math.sqrt(num_spatial))
            
        patch_tokens = patch_tokens.view(B, D, grid_size, grid_size, C_z)
        features_3d = patch_tokens.permute(0, 4, 1, 2, 3).contiguous()
        
        return features_3d


def project_dino_to_global_latent(dino_feat, bbox, global_latent_shape=(37, 40, 40), vae_stride=(4, 8, 8)):
    """Place the resampled lesion features on the full latent grid."""
    B, C, D_dino, H_dino, W_dino = dino_feat.shape
    Z_lat, Y_lat, X_lat = global_latent_shape
    stride_z, stride_y, stride_x = vae_stride
    
    z_min, z_max, y_min, y_max, x_min, x_max = bbox

    l_z_min = max(0, z_min // stride_z)
    l_z_max = min(Z_lat, math.ceil(z_max / stride_z))
    
    l_y_min = max(0, y_min // stride_y)
    l_y_max = min(Y_lat, math.ceil(y_max / stride_y))
    
    l_x_min = max(0, x_min // stride_x)
    l_x_max = min(X_lat, math.ceil(x_max / stride_x))

    target_d = max(1, l_z_max - l_z_min)
    target_h = max(1, l_y_max - l_y_min)
    target_w = max(1, l_x_max - l_x_min)

    dino_resized = F.interpolate(
        dino_feat, 
        size=(target_d, target_h, target_w), 
        mode='trilinear', 
        align_corners=False
    )

    global_dino = torch.zeros(
        (B, C, Z_lat, Y_lat, X_lat), 
        device=dino_feat.device, 
        dtype=dino_feat.dtype
    )

    actual_d = min(target_d, Z_lat - l_z_min)
    actual_h = min(target_h, Y_lat - l_y_min)
    actual_w = min(target_w, X_lat - l_x_min)
    
    global_dino[
        :, 
        :, 
        l_z_min : l_z_min + actual_d, 
        l_y_min : l_y_min + actual_h, 
        l_x_min : l_x_min + actual_w
    ] = dino_resized[:, :, :actual_d, :actual_h, :actual_w]

    return global_dino
