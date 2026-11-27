"""Shared Wan backbone with image/semantic heads and the semantic residual bridge."""

from __future__ import annotations

from functools import lru_cache
import math
from pathlib import Path
from typing import TYPE_CHECKING

import torch
import torch.cuda.amp as amp
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

if TYPE_CHECKING:
    from wan.modules.vace_model import VaceWanModel


SEMANTIC_HINT_SCALE = 0.05
IMAGE_HINT_MIN_SIGMA = 0.45  # Image-noise cutoff shared by joint training and inference.


def make_group_norm(num_channels: int, max_groups: int = 32):
    groups = min(int(max_groups), int(num_channels))
    while groups > 1 and int(num_channels) % groups != 0:
        groups //= 2
    return nn.GroupNorm(groups, int(num_channels))


class DinoGridEmbedding(nn.Module):
    def __init__(self, z_dim: int, model_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            make_group_norm(z_dim),
            nn.Conv3d(z_dim, model_dim, kernel_size=1),
            nn.GELU(approximate="tanh"),
            make_group_norm(model_dim),
        )
        nn.init.xavier_uniform_(self.net[1].weight)
        nn.init.zeros_(self.net[1].bias)

    def forward(self, z_grid):
        return self.net(z_grid)


class RepaProjection(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(int(in_dim)),
            nn.Linear(int(in_dim), int(in_dim)),
            nn.GELU(approximate="tanh"),
            nn.Linear(int(in_dim), int(out_dim)),
        )
        nn.init.normal_(self.net[1].weight, std=0.02)
        nn.init.zeros_(self.net[1].bias)
        nn.init.zeros_(self.net[3].weight)
        nn.init.zeros_(self.net[3].bias)

    def forward(self, tokens):
        return self.net(tokens.float())


class LatentForcingVaceWrapper(nn.Module):
    def __init__(
        self,
        base: VaceWanModel,
        z_dim=1280,
        *,
        use_gradient_checkpointing=True,
        freeze_vace_branch=True,
        z_pre_gate_init=3.0,
        z_t_gate_scale=1.0,
        z_pre_gate_scale=1.0,
    ):
        super().__init__()
        from wan.modules.model import WanLayerNorm
        from wan.modules.vace_model import VaceWanAttentionBlock

        self.base = base
        self.z_dim = z_dim
        self.z_pre_gate_scale = z_pre_gate_scale
        self.z_t_gate_scale = z_t_gate_scale
        self.use_gradient_checkpointing = use_gradient_checkpointing
        self.freeze_vace_branch = freeze_vace_branch
        self.z_t_embedding = DinoGridEmbedding(self.z_dim, self.base.dim)
        self.z_context_embedding = DinoGridEmbedding(self.z_dim, self.base.dim)
        # Reserved historical parameters: keep state_dict keys and optimizer order on resume.
        self.z_joint_pre_embedding = DinoGridEmbedding(self.z_dim, self.base.dim)
        self.z_context_blocks = nn.ModuleList(
            [
                VaceWanAttentionBlock(
                    "t2v_cross_attn",
                    self.base.dim,
                    self.base.ffn_dim,
                    self.base.num_heads,
                    self.base.window_size,
                    self.base.qk_norm,
                    self.base.cross_attn_norm,
                    self.base.eps,
                    block_id=i,
                )
                for i in self.base.vace_layers
            ]
        )
        self.z_time_embedding = nn.Sequential(
            nn.Linear(self.base.freq_dim, self.base.dim),
            nn.SiLU(),
            nn.Linear(self.base.dim, self.base.dim),
        )
        self.z_time_projection = nn.Sequential(
            nn.SiLU(),
            nn.Linear(self.base.dim, self.base.dim * 6),
        )
        self.z_head_norm = WanLayerNorm(self.base.dim, self.base.eps)
        self.z_head = nn.Linear(self.base.dim, self.z_dim)
        self.repa_proj = RepaProjection(self.base.dim, self.z_dim)
        self.z_t_gate = nn.Parameter(torch.tensor(3.0, dtype=torch.float32))
        self.z_pre_gate = nn.Parameter(torch.tensor(float(z_pre_gate_init), dtype=torch.float32))
        # Unused gates retain checkpoint keys and optimizer parameter order.
        self.z_gen_pre_token_gate = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.joint_z_t_gate = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))
        self.joint_z_pre_gate = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))

        for m in self.z_time_embedding.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
                nn.init.zeros_(m.bias)
        for m in self.z_time_projection.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
                nn.init.zeros_(m.bias)
        nn.init.zeros_(self.z_head.weight)
        nn.init.zeros_(self.z_head.bias)

        if self.freeze_vace_branch:
            for p in self.base.vace_blocks.parameters():
                p.requires_grad_(False)
            for p in self.base.vace_patch_embedding.parameters():
                p.requires_grad_(False)

    @property
    def device(self):
        return self.base.patch_embedding.weight.device

    def compute_repa_loss(self, second_layer_tokens, z_pre_grid):
        pred = self.repa_proj(second_layer_tokens)
        target = z_pre_grid.flatten(2).transpose(1, 2).float()
        if pred.shape != target.shape:
            raise ValueError(
                f"REPA token shape mismatch: pred={tuple(pred.shape)} target={tuple(target.shape)}"
            )
        cos_loss = 1.0 - F.cosine_similarity(pred, target, dim=-1).mean()
        pred_norm = F.normalize(pred, p=2, dim=-1)
        target_norm = F.normalize(target, p=2, dim=-1)
        mse_loss = F.mse_loss(pred_norm, target_norm)
        return cos_loss + mse_loss

    def forward_z_context(self, x, z_context_grid, seq_len, kwargs):
        c = self.z_context_embedding(z_context_grid.to(device=x.device, dtype=x.dtype))
        c = c.flatten(2).transpose(1, 2)
        if c.size(1) < seq_len:
            c = torch.cat(
                [c, c.new_zeros(c.size(0), seq_len - c.size(1), c.size(2))],
                dim=1,
            )
        elif c.size(1) > seq_len:
            c = c[:, :seq_len]

        new_kwargs = dict(x=x)
        new_kwargs.update(kwargs)

        # Forward the running condition; keep the skip residual for the corresponding backbone layer.
        hints = []
        for block in self.z_context_blocks:
            if self.use_gradient_checkpointing and self.training:
                c, c_skip = checkpoint(
                    lambda _c, _block=block: _block(_c, **new_kwargs),
                    c,
                    use_reentrant=False,
                )
            else:
                c, c_skip = block(c, **new_kwargs)
            hints.append(c_skip)
        return hints

    def forward(
        self,
        x_t,
        z_t,
        t_x,
        t_z,
        vace_context,
        context,
        vace_context_scale=1.0,
        z_context_grid=None,
        z_context_scale=1.0,
        x_z_time_scale=1.0,
        main_mode="x",
        use_vace_hints=True,
        return_repa=False,
        bridge_stats=None,
    ):
        """
        x_t: noisy VAE(post), [B,16,T_lat,h,w]
        z_t: noisy DINO(post), [B,z_dim,Tp,Hp,Wp]
        t_x, t_z: [B], scaled to Wan train timesteps.
        vace_context: list of [96,T_lat,h,w]
        context: list of [S,4096]
        """
        from wan.modules.model import sinusoidal_embedding_1d

        device = self.device
        if self.base.freqs.device != device:
            self.base.freqs = self.base.freqs.to(device)

        B = x_t.shape[0]
        x_emb = self.base.patch_embedding(
            x_t.to(device).to(dtype=self.base.patch_embedding.weight.dtype)
        )
        z_t_emb = self.z_t_embedding(z_t.to(device).to(dtype=x_emb.dtype))

        z_t_gate = torch.tanh(self.z_t_gate.float()) * float(self.z_t_gate_scale)
        z_pre_gate = torch.tanh(self.z_pre_gate.float()) * float(self.z_pre_gate_scale)
        if tuple(x_emb.shape[2:]) != tuple(z_t_emb.shape[2:]):
            raise ValueError(
                f"X/Z token grids differ: x={tuple(x_emb.shape)}, z_t={tuple(z_t_emb.shape)}"
            )

        grid_sizes = torch.stack(
            [torch.tensor(x_emb.shape[2:], dtype=torch.long, device=device) for _ in range(B)]
        )
        seq_lens = torch.tensor([math.prod(x_emb.shape[2:])] * B, dtype=torch.long, device=device)
        seq_len = int(seq_lens.max().item())

        if main_mode == "x":
            x = x_emb.flatten(2).transpose(1, 2)
        elif main_mode == "z":
            z_tokens = z_t_emb * z_t_gate.to(device=device, dtype=z_t_emb.dtype)
            x = z_tokens.flatten(2).transpose(1, 2)
        else:
            raise ValueError(f"Unknown branch: {main_mode!r}")

        with amp.autocast(dtype=torch.float32):
            e_x = self.base.time_embedding(sinusoidal_embedding_1d(self.base.freq_dim, t_x).float())
            e_z = self.z_time_embedding(sinusoidal_embedding_1d(self.base.freq_dim, t_z).float())
            e0_x = self.base.time_projection(e_x).unflatten(1, (6, self.base.dim))
            e0_z = self.z_time_projection(e_z).unflatten(1, (6, self.base.dim))
            if main_mode == "x":
                e0 = e0_x + float(x_z_time_scale) * e0_z
            else:
                e0 = e0_x + e0_z

        text_context = self.base.text_embedding(
            torch.stack(
                [
                    torch.cat([u, u.new_zeros(self.base.text_len - u.size(0), u.size(1))], dim=0)
                    for u in context
                ],
                dim=0,
            )
        )

        kwargs = dict(
            e=e0,
            seq_lens=seq_lens,
            grid_sizes=grid_sizes,
            freqs=self.base.freqs,
            context=text_context,
            context_lens=None,
        )

        if use_vace_hints:
            if self.freeze_vace_branch:
                with torch.no_grad():
                    vace_hints = self.base.forward_vace(x.detach(), vace_context, seq_len, kwargs)
                vace_hints = [h.detach() for h in vace_hints]
            else:
                vace_hints = self.base.forward_vace(x, vace_context, seq_len, kwargs)
        else:
            vace_hints = None

        if z_context_grid is not None and float(z_context_scale) != 0.0:
            z_hints = self.forward_z_context(
                x,
                z_context_grid.to(device=device, dtype=x_emb.dtype),
                seq_len,
                kwargs,
            )
            z_hint_scale = z_pre_gate.to(device=device, dtype=x.dtype) * float(z_context_scale)
        else:
            z_hints = [torch.zeros_like(x)] * len(self.z_context_blocks)
            z_hint_scale = x.new_tensor(0.0)

        # Add anatomical and semantic residuals at matching backbone layers.
        if vace_hints is None:
            hints = [zh * z_hint_scale for zh in z_hints]
        else:
            hints = [
                vh * vace_context_scale + zh * z_hint_scale for vh, zh in zip(vace_hints, z_hints)
            ]
        if bridge_stats is not None:
            record_injection(bridge_stats, z_pre_gate, z_hint_scale, z_hints)
        kwargs["hints"] = hints
        kwargs["context_scale"] = 1.0

        second_layer_tokens = None
        for block_idx, block in enumerate(self.base.blocks):
            if self.use_gradient_checkpointing and self.training:
                x = checkpoint(
                    lambda _x, _block=block: _block(_x, **kwargs),
                    x,
                    use_reentrant=False,
                )
            else:
                x = block(x, **kwargs)
            if block_idx == 1:
                second_layer_tokens = x

        if main_mode == "z":
            tokens = self.z_head(self.z_head_norm(x)).transpose(1, 2)
            return None, tokens.reshape(B, self.z_dim, *x_emb.shape[2:]).float()
        pred = self.base.unpatchify(self.base.head(x, e_x), grid_sizes)
        pred = torch.stack(pred, dim=0).float()
        return (pred, None, second_layer_tokens) if return_repa else (pred, None)


@torch.no_grad()
def check_training_bridge(model):
    # A zero gate and zero output projections together block gradients through the bridge.
    gate = float(model.z_pre_gate.item())
    scale = float(model.z_pre_gate_scale)
    if not math.isfinite(gate) or not math.isfinite(scale) or scale == 0:
        raise ValueError("Nonfinite gate or inactive semantic bridge scale")
    if gate == 0 and all(
        torch.count_nonzero(p).item() == 0
        for block in model.z_context_blocks
        for p in block.after_proj.parameters()
    ):
        raise ValueError(
            "Semantic gate and all hint output projections are exactly zero. "
            "Training cannot open this path. Inspect the checkpoint; it was not modified."
        )


@torch.no_grad()
def record_injection(stats, gate, multiplier, hints):
    # Reduce each layer separately rather than concatenating large feature tensors.
    n = sum(h.numel() for h in hints)
    norms = torch.stack(
        [torch.linalg.vector_norm(h.detach() * multiplier, dtype=torch.float32) for h in hints]
    )
    injected = torch.linalg.vector_norm(norms) / math.sqrt(n)
    stats.update(gate=float(gate), multiplier=float(multiplier), rms=float(injected))


def restore_generator(model, ckpt):
    state = ckpt.get("model", ckpt.get("state_dict", ckpt))
    model.load_state_dict({k.removeprefix("module."): v for k, v in state.items()}, strict=True)


def load_components(
    ckpt_dir,
    dino_path,
    device,
    resume="",
    *,
    training=False,
    z_t_gate_scale=1.0,
    z_pre_gate_scale=1.0,
):
    from wan.configs import WAN_CONFIGS
    from wan.modules.dino import CTDinoExtractor
    from wan.modules.vae import WanVAE
    from wan.modules.vace_model import VaceWanModel

    cfg = WAN_CONFIGS["vace-1.3B"]
    vae = WanVAE(vae_pth=str(Path(ckpt_dir) / cfg.vae_checkpoint), device=device)
    vae.model.eval().requires_grad_(False)
    dino = CTDinoExtractor(pth_path=dino_path, device=device).eval().requires_grad_(False)
    model = LatentForcingVaceWrapper(
        VaceWanModel.from_pretrained(ckpt_dir).to(device),
        freeze_vace_branch=not training,
        use_gradient_checkpointing=training,
        z_t_gate_scale=z_t_gate_scale,
        z_pre_gate_scale=z_pre_gate_scale,
    ).to(device)
    state = {}
    if resume:
        state = torch.load(resume, map_location="cpu", weights_only=True)
        restore_generator(model, state)
        # Release the CPU weights; only the trainer needs the optimizer and RNG state.
        state = {
            k: state[k]
            for k in ("step", "optim", "patient_rng", "torch_rng", "cuda_rng")
            if training and k in state
        }
    return model.train(training), vae, dino, cfg, state


def check_regimen_tokens(tokenizer, rows):
    """Check the same truncated, non-padding token IDs that the frozen T5 sees."""
    from .dataset import ARMS, condition_text

    for row in rows:
        prompts = [condition_text(row, arm) for arm in ARMS]
        ids, masks = tokenizer(prompts, return_mask=True, add_special_tokens=True)
        a, b = [seq[mask.bool()] for seq, mask in zip(ids, masks)]
        if torch.equal(a, b):
            raise ValueError(f"{row['patient_id']}: T5 cannot distinguish the two regimen prompts")


def text_encoder(root, cfg, device, rows):
    from wan.modules.t5 import T5EncoderModel

    # Keep the frozen encoder off the GPU used for the two trainable branches.
    encoder = T5EncoderModel(
        text_len=cfg.text_len,
        dtype=torch.float32,
        device="cpu",
        checkpoint_path=str(Path(root) / cfg.t5_checkpoint),
        tokenizer_path=str(Path(root) / cfg.t5_tokenizer),
    )

    check_regimen_tokens(encoder.tokenizer, rows)
    @lru_cache(maxsize=16)
    @torch.no_grad()
    def encode(text):
        return encoder([text], torch.device("cpu"))[0].detach().to(dtype=cfg.param_dtype)

    return lambda text: [encode(text).to(device)]


def mask_latent(mask, stride):
    """Pack each in-plane VAE patch into channels, then align the temporal dimension."""
    _, depth, height, width = mask.shape
    sd, sh, sw = stride
    grid = mask[0].reshape(depth, height // sh, sh, width // sw, sw)
    grid = grid.permute(2, 4, 0, 1, 3).reshape(1, sh * sw, depth, height // sh, width // sw)
    return F.interpolate(
        grid, size=((depth + 3) // sd, height // sh, width // sw), mode="nearest-exact"
    )[0]


def videos(ct):
    return list(ct.permute(0, 2, 1, 3, 4).expand(-1, 3, -1, -1, -1).contiguous().unbind())


@torch.no_grad()
def semantic_grid(dino, ct, grid, chunk=8):
    slices = ct.transpose(1, 2)
    chunks = slices.split(chunk, dim=2) if chunk > 0 else (slices,)
    z = torch.cat([dino(part) for part in chunks], dim=2)
    z = F.interpolate(z.float(), size=grid, mode="trilinear", align_corners=False)
    dims = (1, 2, 3, 4)
    return (z - z.mean(dim=dims, keepdim=True)) / z.std(dim=dims, keepdim=True).clamp_min(1e-6)


@torch.no_grad()
def encode_patient(model, vae, dino, cfg, pre, mask, chunk=8):
    frames = videos(pre)
    masks = list(mask.transpose(1, 2).contiguous().unbind())
    binary = [(m > 0.5).float() for m in masks]
    with torch.autocast("cuda", dtype=cfg.param_dtype):
        x_pre = torch.stack(vae.encode(frames)).float()
        outside = vae.encode([im * (1 - m) for im, m in zip(frames, binary)])
        inside = vae.encode([im * m for im, m in zip(frames, binary)])
        # VACE context concatenates encoded background, encoded lesion and the packed mask.
        ctx = [
            torch.cat([o, i, mask_latent(m, cfg.vae_stride)], dim=0)
            for o, i, m in zip(outside, inside, masks)
        ]
        grid = model.base.patch_embedding(x_pre.to(cfg.param_dtype)).shape[2:]
    return dict(x_pre=x_pre, z_pre=semantic_grid(dino, pre, grid, chunk), vace_ctx=ctx)
