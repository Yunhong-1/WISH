"""Multimodal survival model used independently in each factual treatment arm."""
from typing import List, Optional, Tuple

import numpy as np
import torch
from torch import nn

from .dataset import CATEGORIES, CONTINUOUS

def cox_ph_loss(
    risk_scores: torch.Tensor,
    times: torch.Tensor,
    events: torch.Tensor,
) -> torch.Tensor:
    """Negative Cox partial log-likelihood; a larger score indicates higher risk."""
    risk_scores = risk_scores.float().view(-1)
    times = times.float().view(-1)
    events = events.float().view(-1)

    n_events = events.sum()

    if n_events <= 0:
        return torch.tensor(
            0.0,
            device=risk_scores.device,
            requires_grad=True,
        )

    order = torch.argsort(times, descending=True)

    risk_sorted = risk_scores[order]
    events_sorted = events[order]

    _, counts = torch.unique_consecutive(times[order], return_counts=True)
    last_in_group = (counts.cumsum(0)-1).repeat_interleave(counts)
    log_cum_hazard = torch.logcumsumexp(risk_sorted, dim=0)[last_in_group]

    event_mask = events_sorted > 0.5

    loss = -torch.mean(
        risk_sorted[event_mask] - log_cum_hazard[event_mask]
    )

    return loss


def pairwise_ranking_loss(
    risk_scores: torch.Tensor,
    times: torch.Tensor,
    events: torch.Tensor,
    margin: float = 0.1,
) -> torch.Tensor:
    """
    Smooth pairwise ranking loss for comparable survival pairs.

    For a comparable pair (i, j), if i has event and shorter survival time
    than j, the model should assign risk_i > risk_j.
    """
    risk_scores = risk_scores.float().view(-1)
    times = times.float().view(-1)
    events = events.float().view(-1)

    risk_i = risk_scores[:, None]
    risk_j = risk_scores[None, :]

    comparable = (events[:, None] > 0.5) & (times[:, None] < times[None, :])

    if comparable.sum() <= 0:
        return torch.tensor(
            0.0,
            device=risk_scores.device,
            requires_grad=True,
        )

    risk_diff = risk_i - risk_j
    losses = torch.nn.functional.softplus(float(margin) - risk_diff)

    return losses[comparable].mean()


def concordance_index(
    risk_scores: np.ndarray,
    times: np.ndarray,
    events: np.ndarray,
) -> float:
    """Harrell's C-index for right-censored survival; higher scores indicate higher risk."""
    risk_scores = np.asarray(risk_scores, dtype=np.float64)
    times = np.asarray(times, dtype=np.float64)
    events = np.asarray(events)
    if (risk_scores.ndim != 1 or risk_scores.shape != times.shape or events.shape != times.shape
            or not np.isfinite(risk_scores).all() or not np.isfinite(times).all()
            or not np.isin(events, (0, 1)).all()):
        raise ValueError("C-index requires one finite risk, time and binary event per patient")

    n = len(risk_scores)

    concordant = 0.0
    discordant = 0.0

    for i in range(n):
        if events[i] != 1:
            continue

        for j in range(n):
            if i == j:
                continue

            if times[j] <= times[i]:
                continue

            if risk_scores[i] > risk_scores[j]:
                concordant += 1.0
            elif risk_scores[i] < risk_scores[j]:
                discordant += 1.0
            else:
                concordant += 0.5
                discordant += 0.5

    total = concordant + discordant

    if total <= 0:
        raise ValueError("C-index is undefined without comparable survival pairs")

    return concordant / total

def group_norm_3d(channels: int, max_groups: int = 32) -> nn.GroupNorm:
    for groups in range(min(max_groups, channels), 0, -1):
        if channels % groups == 0:
            return nn.GroupNorm(groups, channels)

    return nn.GroupNorm(1, channels)


class BasicBlock3D(nn.Module):
    expansion = 1

    def __init__(
        self,
        in_planes: int,
        planes: int,
        stride: int = 1,
        downsample: Optional[nn.Module] = None,
    ):
        super().__init__()

        self.conv1 = nn.Conv3d(
            in_planes,
            planes,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        )
        self.bn1 = group_norm_3d(planes)
        self.relu = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv3d(
            planes,
            planes,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        self.bn2 = group_norm_3d(planes)

        self.downsample = downsample

    def forward(self, x):
        identity = x

        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))

        if self.downsample is not None:
            identity = self.downsample(x)

        out = out + identity
        out = self.relu(out)

        return out


class ResNet3D(nn.Module):
    """Encode a CT volume into spatial tokens and a pooled feature vector."""

    def __init__(
        self,
        in_channels: int,
        base_width: int = 64,
    ):
        super().__init__()

        self.in_planes = base_width
        self.out_dim = base_width * 8

        self.conv1 = nn.Conv3d(
            in_channels,
            base_width,
            kernel_size=7,
            stride=2,
            padding=3,
            bias=False,
        )
        self.bn1 = group_norm_3d(base_width)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool3d(
            kernel_size=3,
            stride=2,
            padding=1,
        )

        self.layer1 = self._make_layer(base_width, 2, stride=1)
        self.layer2 = self._make_layer(base_width * 2, 2, stride=2)
        self.layer3 = self._make_layer(base_width * 4, 2, stride=2)
        self.layer4 = self._make_layer(base_width * 8, 2, stride=2)

        self.avgpool = nn.AdaptiveAvgPool3d(1)

        self._init_weights()

    def _make_layer(
        self,
        planes: int,
        num_blocks: int,
        stride: int,
    ):
        downsample = None

        if stride != 1 or self.in_planes != planes:
            downsample = nn.Sequential(
                nn.Conv3d(
                    self.in_planes,
                    planes,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                group_norm_3d(planes),
            )

        layers = [
            BasicBlock3D(
                self.in_planes,
                planes,
                stride=stride,
                downsample=downsample,
            )
        ]

        self.in_planes = planes

        for _ in range(1, num_blocks):
            layers.append(
                BasicBlock3D(
                    self.in_planes,
                    planes,
                    stride=1,
                    downsample=None,
                )
            )

        return nn.Sequential(*layers)

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(
                    m.weight,
                    mode="fan_out",
                    nonlinearity="relu",
                )

            elif isinstance(m, nn.GroupNorm):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0.0)

    def forward_features(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        return x

    def forward_tokens(self, x) -> Tuple[torch.Tensor, torch.Tensor]:
        fmap = self.forward_features(x)

        pooled = self.avgpool(fmap)
        pooled = pooled.view(pooled.size(0), -1)

        tokens = fmap.flatten(2).transpose(1, 2).contiguous()

        return tokens, pooled

    def forward(self, x):
        _, pooled = self.forward_tokens(x)
        return pooled

    def get_early_params(self):
        params = []

        for module in [
            self.conv1,
            self.bn1,
            self.layer1,
            self.layer2,
            self.layer3,
        ]:
            params.extend(list(module.parameters()))

        return params


class PhaseAttentionAggregator(nn.Module):
    """Pool valid imaging phases for each patient, excluding padded entries."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int = 256,
        num_heads: int = 8,
        dropout: float = 0.1,
        mlp_ratio: float = 2.0,
        use_phase_type_embedding: bool = False,
        num_phase_types: int = 3,
    ):
        super().__init__()

        self.cls_token = nn.Parameter(torch.zeros(1, 1, in_dim))
        self.use_phase_type_embedding = bool(use_phase_type_embedding)
        self.num_phase_types = int(max(num_phase_types, 1))

        if self.use_phase_type_embedding:
            self.phase_type_embedding = nn.Embedding(
                self.num_phase_types,
                in_dim,
            )
        else:
            self.phase_type_embedding = None

        self.phase_norm = nn.LayerNorm(in_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=in_dim,
            num_heads=num_heads,
            dropout=dropout,
        )
        self.attn_drop = nn.Dropout(dropout)

        hidden_dim = int(in_dim * mlp_ratio)

        self.ffn_norm = nn.LayerNorm(in_dim)
        self.ffn = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, in_dim),
            nn.Dropout(dropout),
        )

        self.feat_proj = nn.Sequential(
            nn.Linear(in_dim * 3, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        nn.init.trunc_normal_(self.cls_token, std=0.02)
        if self.phase_type_embedding is not None:
            nn.init.trunc_normal_(self.phase_type_embedding.weight, std=0.02)

    def forward(
        self,
        phase_feats: torch.Tensor,
        phase_mask: Optional[torch.Tensor] = None,
        phase_type_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if phase_feats.dim() != 3:
            raise ValueError(
                f"Expected phase_feats of shape (B, P, C); got {tuple(phase_feats.shape)}"
            )

        batch_size, n_phases, _ = phase_feats.shape

        if phase_mask is None:
            phase_mask = torch.ones(
                batch_size,
                n_phases,
                dtype=torch.bool,
                device=phase_feats.device,
            )
        else:
            phase_mask = phase_mask.to(
                device=phase_feats.device,
                dtype=torch.bool,
            )

        if tuple(phase_mask.shape) != (batch_size, n_phases):
            raise ValueError(
                f"Expected phase_mask of shape {(batch_size, n_phases)}; got {tuple(phase_mask.shape)}"
            )

        if not torch.all(phase_mask.any(dim=1)):
            raise ValueError("Each patient must have at least one valid imaging phase")

        if self.phase_type_embedding is not None:
            if phase_type_ids is None:
                phase_type_ids = torch.zeros(
                    batch_size,
                    n_phases,
                    dtype=torch.long,
                    device=phase_feats.device,
                )
            else:
                phase_type_ids = phase_type_ids.to(
                    device=phase_feats.device,
                    dtype=torch.long,
                )

                if tuple(phase_type_ids.shape) != (batch_size, n_phases):
                    raise ValueError(
                        "phase_type_ids shape should be "
                        f"{(batch_size, n_phases)}, got {tuple(phase_type_ids.shape)}"
                    )

                phase_type_ids = phase_type_ids.clamp(
                    min=0,
                    max=self.num_phase_types - 1,
                )

            phase_feats = phase_feats + self.phase_type_embedding(phase_type_ids)

        x = self.phase_norm(phase_feats)
        query = self.cls_token.expand(batch_size, -1, -1)

        attn_out, _ = self.attn(
            query=query.transpose(0, 1),
            key=x.transpose(0, 1),
            value=x.transpose(0, 1),
            key_padding_mask=~phase_mask,
            need_weights=False,
        )

        attn_feat = query + self.attn_drop(attn_out.transpose(0, 1))
        attn_feat = attn_feat + self.ffn(self.ffn_norm(attn_feat))
        attn_feat = attn_feat.squeeze(1)

        mask_float = phase_mask.unsqueeze(-1).to(dtype=phase_feats.dtype)
        phase_count = mask_float.sum(dim=1).clamp_min(1.0)

        mean_pool = (phase_feats * mask_float).sum(dim=1) / phase_count

        neg_inf = torch.finfo(phase_feats.dtype).min
        max_pool = phase_feats.masked_fill(~phase_mask.unsqueeze(-1), neg_inf)
        max_pool = max_pool.max(dim=1).values

        return self.feat_proj(
            torch.cat([attn_feat, mean_pool, max_pool], dim=1)
        )


class TabularEncoder(nn.Module):
    """Combine normalized continuous variables with categorical embeddings."""

    def __init__(
        self,
        n_continuous: int,
        cat_num_classes: List[int],
        embed_dim: int = 8,
        hidden_dim: int = 256,
        out_dim: int = 128,
        dropout: float = 0.3,
    ):
        super().__init__()

        self.n_continuous = n_continuous
        self.cat_num_classes = cat_num_classes
        self.embed_dim = embed_dim

        self.embeddings = nn.ModuleList()

        for n_cls in cat_num_classes:
            self.embeddings.append(nn.Embedding(n_cls, embed_dim))

        total_cat_dim = len(cat_num_classes) * embed_dim
        total_dim = n_continuous + total_cat_dim

        self.cont_norm = (
            nn.LayerNorm(n_continuous)
            if n_continuous > 0
            else None
        )

        self.mlp = nn.Sequential(
            nn.Linear(total_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),

            nn.Linear(hidden_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)

                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, 0, 0.02)

    def forward(self, continuous: torch.Tensor, categorical: torch.Tensor):
        parts = []

        if self.n_continuous > 0 and self.cont_norm is not None:
            cont = self.cont_norm(continuous)
            parts.append(cont)

        for i, emb in enumerate(self.embeddings):
            cat_i = categorical[:, i]
            parts.append(emb(cat_i))

        if len(parts) == 0:
            raise ValueError("TabularEncoder requires at least one input feature")

        x = torch.cat(parts, dim=1)

        return self.mlp(x)


class SurvivalModel(nn.Module):
    def __init__(self, base_width=64, fusion=256, *, pre_only=False):
        super().__init__()
        self.encoder = ResNet3D(in_channels=1, base_width=base_width)
        dim = self.encoder.out_dim
        self.phase = PhaseAttentionAggregator(dim, fusion, use_phase_type_embedding=True, num_phase_types=2)
        self.change = None
        if not pre_only:
            self.change = nn.Sequential(nn.Linear(dim*5, fusion), nn.LayerNorm(fusion),
                nn.GELU(), nn.Dropout(.4), nn.Linear(fusion, fusion))
            nn.init.zeros_(self.change[-1].weight)
            nn.init.zeros_(self.change[-1].bias)
        self.clinical = TabularEncoder(len(CONTINUOUS), [len(c) for c in CATEGORIES.values()],
                                      hidden_dim=128, out_dim=64, dropout=.4)
        self.fusion = nn.Sequential(nn.Linear(fusion+64, fusion), nn.LayerNorm(fusion),
            nn.GELU(), nn.Dropout(.4), nn.Linear(fusion, fusion), nn.LayerNorm(fusion),
            nn.GELU(), nn.Dropout(.4))
        self.risk = nn.Sequential(nn.Linear(fusion, fusion), nn.LayerNorm(fusion),
            nn.ReLU(), nn.Dropout(.4), nn.Linear(fusion,fusion//2), nn.LayerNorm(fusion//2),
            nn.ReLU(), nn.Dropout(.4), nn.Linear(fusion//2,1))

    def get_param_groups(self, lr, encoder_lr_mult):
        return [{"params": self.encoder.parameters(), "lr": lr*encoder_lr_mult},
                {"params": [p for n,p in self.named_parameters() if not n.startswith("encoder.")], "lr": lr}]

    def forward(self, image_rois, image_phase_type, image_phase_mask, tab_continuous, tab_categorical):
        b, n, c, d, h, w = image_rois.shape
        times = [0, 0] if self.change is None else [0, 1, 0, 1]
        if (n != len(times) or image_phase_type.shape != (b, n) or image_phase_mask.shape != (b, n)
                or not image_phase_mask.all() or not (image_phase_type == image_phase_type.new_tensor(times)).all()):
            raise ValueError(f"Expected registered A/V images with time-point IDs {times}")
        _, pooled = self.encoder.forward_tokens(image_rois.reshape(b*n,c,d,h,w))
        pooled = pooled.reshape(b,n,-1)
        img = self.phase(pooled, image_phase_mask, image_phase_type)
        if self.change is not None:
            # Image order: A pre, A post, V pre, V post.
            pre, post = pooled[:, 0::2].mean(1), pooled[:, 1::2].mean(1)
            delta = post-pre
            img = img + self.change(torch.cat([pre,post,delta,delta.abs(),pre*post], dim=1))
        tab = self.clinical(tab_continuous,tab_categorical)
        return self.risk(self.fusion(torch.cat([img,tab], dim=1))).flatten()
