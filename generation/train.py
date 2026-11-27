"""Train WISH on one matched patient (two registered phases) per optimizer step."""

import argparse
from pathlib import Path
import random
import sys

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

if not __package__:  # Also allow: python generation/<entry>.py
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "generation"
from .dataset import ARMS, PHASES, GenerationDataset, condition_text, prepare_volume
from .gen_network import (
    IMAGE_HINT_MIN_SIGMA, SEMANTIC_HINT_SCALE, check_training_bridge, encode_patient, load_components, semantic_grid,
    text_encoder, videos,
)


def sample_sigma_with_shift(B, device, sigma_shift, sigma_min, sigma_max, generator=None):
    if generator is None:
        u = torch.rand((B,), device=device, dtype=torch.float32)
    else:
        u = torch.rand((B,), device=device, dtype=torch.float32, generator=generator)
    u = u.clamp_(1e-6, 1 - 1e-6)
    s = float(sigma_shift) if sigma_shift is not None else 1.0
    sigma = (s * u) / (1.0 - u + s * u)
    return sigma.clamp_(float(sigma_min), float(sigma_max))


def sample_joint_sigma(sigma):
    detail = 0.02 + (0.25 - 0.02) * torch.rand_like(sigma)
    return torch.where(torch.rand_like(sigma) < 0.65, detail, sigma)


def image_hint_scale(sigma_x):
    # Both treatments use the same semantic-dropout draw within a phase.
    if (sigma_x < IMAGE_HINT_MIN_SIGMA).item() or (torch.rand((), device=sigma_x.device) < 0.30).item():
        return 0.0
    return SEMANTIC_HINT_SCALE


def image_flow(pred, target, lesion, high, lesion_weight, high_weight):
    weight = 1 + lesion_weight * lesion + high_weight * high
    return ((pred.float() - target.float()).square() * weight).mean()


def response(pred, observed, pre, mask, pool):
    def local(x):
        return F.avg_pool3d(x, pool, stride=pool, ceil_mode=True, count_include_pad=False)

    support = local(mask.float())

    def change(x):
        return local(
            (x.float() - pre.float()).abs().mean(dim=1, keepdim=True) * mask
        ) / support.clamp_min(1e-12)

    return change(pred), change(observed), support > 0


def phase_loss(a, v):
    predicted_a, observed_a, mask_a = a
    predicted_v, observed_v, mask_v = v
    # Match the observed arterial-minus-venous response, not the phase images themselves.
    shared = mask_a & mask_v
    if not shared.any():
        raise ValueError("No common lesion support across registered phases")
    return F.smooth_l1_loss((predicted_a - predicted_v)[shared], (observed_a - observed_v)[shared])


@torch.no_grad()
def lesion_grid_support(mask, latent_shape):
    """Map the pretreatment lesion to the latent grid without losing a small nonempty ROI."""
    if mask.ndim != 5 or mask.shape[:2] != (1, 1):
        raise ValueError("Expected one patient, one phase and a single lesion-mask channel")
    source = mask.shape[2:]
    if len(latent_shape) != 3 or any(not 1 <= k <= n for n, k in zip(source, latent_shape)):
        raise ValueError("Expected a three-dimensional downsampling grid")
    fine = mask > 0.5
    shape = []
    for axis, (n, k) in enumerate(zip(source, latent_shape), start=2):
        offsets = (n + k - 1) // k
        shape.extend((k, offsets))
        # Index at cell i and fractional offset j/s: floor((i + j/s) * n/k).
        # At j=0 this is nearest downsampling; e.g. depth 145 -> 37 need not divide evenly.
        if k * offsets != n:
            idx = torch.arange(k * offsets, device=mask.device) * n // (k * offsets)
            fine = fine.index_select(axis, idx)
    cells = fine.reshape(1, 1, *shape)
    nearest = cells[:, :, :, 0, :, 0, :, 0]
    # If the usual grid misses the entire lesion, retain cells overlapping the original
    # mask instead of treating the lesion as background. No treatment information is used.
    if nearest.any():
        return nearest.float()
    support = cells.any(dim=(3, 5, 7))
    if not support.any():
        raise ValueError("Empty pretreatment lesion mask")
    return support.float()


CF_STAT_NAMES = ("cf_identical_frac", "cf_local_zero_frac", "cf_below_margin_frac",
                 "cf_top_mean", "cf_bg_mean", "cf_local_loss", "cf_bg_loss")


def paired_loss(factual, alternative, mask, margin, q, dilation, loc_weight, bg_weight,
                *, return_stats=False):
    if not 0 < q <= 1 or margin < 0 or dilation < 0:
        raise ValueError("Invalid counterfactual margin, quantile or dilation")
    import math

    d = (factual.float() - alternative.float()).abs()
    r = mask.float()
    for _ in range(dilation):
        r = F.max_pool3d(r, 3, stride=1, padding=1)
    inside = (r > 0.5).expand_as(d)
    local = d[inside]
    if not local.numel():
        raise ValueError("Empty lesion after mapping to the latent grid")
    # The margin applies to the mean of the top local differences, not each voxel.
    peak = local.topk(max(1, math.ceil(q * local.numel()))).values.mean()
    bg = d[~inside]
    bg_mean = bg.mean() if bg.numel() else d.sum() * 0
    local_loss = loc_weight * F.relu(margin - peak)
    background_loss = bg_weight * bg_mean
    loss = local_loss + background_loss
    if not return_stats:
        return loss
    with torch.no_grad():
        stats = torch.stack((
            ~d.any(), ~local.any(), peak < margin, peak, bg_mean,
            local_loss.reshape(()), background_loss,
        )).float()
    return loss, stats


@torch.no_grad()
def training_latents(model, vae, dino, cfg, batch, device, high_threshold):
    pre, mask, post = (
        prepare_volume(batch[k], device) for k in ("image.pre", "label.pre", "image.post")
    )
    pack = encode_patient(model, vae, dino, cfg, pre, mask)
    with torch.autocast("cuda", dtype=cfg.param_dtype):
        post_latent = torch.stack(vae.encode(videos(post))).float()
    size = post_latent.shape[2:]
    pre_m_lat = lesion_grid_support(mask.transpose(1, 2), size)
    intensity = F.interpolate(
        post.transpose(1, 2), size=size, mode="trilinear", align_corners=False
    )
    return dict(
        **pack,
        x_post=post_latent,
        z_post=semantic_grid(dino, post, pack["z_pre"].shape[2:]),
        pre_m_lat=pre_m_lat,
        high_int_lat=(intensity > high_threshold).float(),
    )


def phase_forward(model, pack, cfg, factual, alternative, args, warmup, bridge_stats=None):
    pre, post, zpre, zpost = [pack[key] for key in ("x_pre", "x_post", "z_pre", "z_post")]
    device, dtype = post.device, cfg.param_dtype
    s = sample_sigma_with_shift(1, device, 3.0, 0.0001, 0.9999)
    if not warmup:
        s = sample_joint_sigma(s)
    sx, sz = (torch.ones_like(s), s) if warmup else (s, (s - 0.30).clamp_min(0))
    ex, ez = torch.randn_like(post), torch.randn_like(zpost)
    x, z = (1 - sx) * post + sx * ex, (1 - sz) * zpost + sz * ez
    common = dict(
        z_t=z.to(dtype),
        t_z=sz * cfg.num_train_timesteps,
        vace_context=[v.to(dtype) for v in pack["vace_ctx"]],
    )
    with torch.autocast("cuda", dtype=dtype):
        _, vz = model(
            x_t=ex.to(dtype),
            t_x=torch.ones_like(s) * cfg.num_train_timesteps,
            context=factual,
            z_context_grid=zpre.to(dtype),
            z_context_scale=SEMANTIC_HINT_SCALE,
            main_mode="z",
            use_vace_hints=False,
            **common,
        )
        lz = F.mse_loss(vz.float(), ez - zpost)
        if warmup:
            return lz, None, None
        # Joint training shares observed noisy semantics across arms; only the treatment text changes.
        image = dict(
            x_t=x.to(dtype),
            t_x=sx * cfg.num_train_timesteps,
            main_mode="x",
            z_context_grid=z.to(dtype),
            z_context_scale=image_hint_scale(sx),
            x_z_time_scale=0.0,
            use_vace_hints=True,
            **common,
        )
        vf, _, tokens = model(context=factual, return_repa=True, bridge_stats=bridge_stats, **image)
        va, _ = model(context=alternative, **image)
    mask = pack["pre_m_lat"]
    f, a = x - sx * vf.float(), x - sx * va.float()
    lcf, cf_stats = paired_loss(
        f,
        a,
        mask,
        args.margin,
        args.top_fraction,
        args.dilation,
        args.local_weight,
        args.background_weight,
        return_stats=True,
    )
    limg = image_flow(
        vf, ex - post, mask, pack["high_int_lat"], args.lesion_weight, args.high_weight
    )
    loss = limg + 0.2 * lz + 0.1 * model.compute_repa_loss(tokens.float(), zpre) + lcf
    return loss, response(f, post, pre, mask, args.pool), cf_stats


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("manifest", "ckpt-dir", "dino-path", "out-dir"):
        p.add_argument("--" + k, required=True)
    p.add_argument("--phase-weight", type=float, default=0.1, help="Cross-phase loss weight (default: 0.1)")
    p.add_argument("--dilation", type=int, default=1)
    p.add_argument("--pool", type=int, default=3)
    p.add_argument("--lesion-weight", type=float, default=10.0)
    p.add_argument("--high-weight", type=float, default=8.0)
    p.add_argument("--margin", type=float, default=0.030)
    p.add_argument("--top-fraction", type=float, default=0.30)
    p.add_argument("--local-weight", type=float, default=0.25)
    p.add_argument("--background-weight", type=float, default=0.005)
    p.add_argument(
        "--high-threshold",
        type=float,
        default=0.85,
        help="Training threshold in normalized CT units",
    )
    p.add_argument("--steps", type=int, default=60000)
    p.add_argument("--warmup", type=int, default=8000)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--save-every", type=int, default=4000)
    p.add_argument("--resume")
    args = p.parse_args(argv)
    if not (
        0 <= args.warmup < args.steps
        and args.phase_weight > 0
        and args.pool >= 1
        and args.dilation >= 1
        and args.save_every >= 1
        and 0 < args.top_fraction <= 1
    ):
        p.error("Invalid training schedule or loss parameters")
    return args


def main():
    args = parse_args()
    dataset = GenerationDataset(args.manifest, "train_generator", split="train")
    if not dataset.rows or any(r["received"] not in ARMS for r in dataset.rows):
        raise ValueError("Training manifest must contain patients with known received regimens")
    device = torch.device("cuda")
    torch.manual_seed(args.seed)
    model, vae, dino, cfg, state = load_components(
        args.ckpt_dir, args.dino_path, device, resume=args.resume or "", training=True
    )
    step = int(state.get("step", 0))
    check_training_bridge(model)
    opt = torch.optim.AdamW(
        (v for v in model.parameters() if v.requires_grad), lr=0.0001, weight_decay=0.0
    )
    rng = random.Random(args.seed)
    encode = text_encoder(args.ckpt_dir, cfg, device, dataset.rows)
    if args.resume:
        opt.load_state_dict(state["optim"])
        rng.setstate(state["patient_rng"])
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        del state
    model.train()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cf_sums = torch.zeros(len(CF_STAT_NAMES), device=device)
    cf_pairs = 0
    for k in range(step, args.steps):
        row = rng.choice(dataset.rows)
        f = row["received"]
        alt = ARMS[1 - ARMS.index(f)]
        warmup = k < args.warmup
        ctx = encode(condition_text(row, f))
        cf = None if warmup else encode(condition_text(row, alt))
        opt.zero_grad(set_to_none=True)
        losses, maps, reference = [], [], None
        stats = {}
        for phase in [rng.choice(PHASES)] if warmup else PHASES:
            batch = dataset.read_phase(row, phase, reference)
            reference = batch["reference"]
            pack = training_latents(model, vae, dino, cfg, batch, device, args.high_threshold)
            probe = (
                stats
                if not warmup and phase == PHASES[0] and (k == args.warmup or (k + 1) % 200 == 0)
                else None
            )

            def evaluate(post, data=pack, probe=probe):
                return phase_forward(
                    model, {**data, "x_post": post}, cfg, ctx, cf, args, warmup, probe
                )

            loss, region, cf_stats = checkpoint(evaluate, pack["x_post"], use_reentrant=False)
            # Count each phase outside checkpointed code so backward recomputation does not count it twice.
            if cf_stats is not None:
                cf_sums.add_(cf_stats)
                cf_pairs += 1
            losses.append(loss)
            maps.append(region)
        loss = torch.stack(losses).mean()
        if not warmup:
            loss = loss + args.phase_weight * phase_loss(*maps)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite loss at step {k}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if cf_pairs and (k == args.warmup or (k + 1) % 20 == 0 or k + 1 == args.steps):
            means = (cf_sums / cf_pairs).tolist()
            fields = " ".join(f"{name}={value:.6g}" for name, value in zip(CF_STAT_NAMES, means))
            print(f"step={k + 1} cf_pairs={cf_pairs} {fields}", flush=True)
            cf_sums.zero_()
            cf_pairs = 0
        if stats:
            print(
                f"step={k + 1} factual_A_gate={stats['gate']:.7g} "
                f"injection_multiplier={stats['multiplier']:.7g} "
                f"injected_semantic_rms={stats['rms']:.7g}",
                flush=True,
            )
        if (k + 1) % 20 == 0:
            print(
                f"step={k + 1} loss={loss.item():.5f} semantic_gate={model.z_pre_gate.tanh().item():.6f}",
                flush=True,
            )
        if (k + 1) % args.save_every == 0 or k + 1 == args.steps:
            dest = out / "last.pt"
            tmp = dest.with_suffix(".tmp")
            torch.save(
                dict(
                    model=model.state_dict(),
                    optim=opt.state_dict(),
                    step=k + 1,
                    args={k: v for k, v in vars(args).items()
                          if k not in {"manifest", "ckpt_dir", "dino_path", "out_dir", "resume"}},
                    patient_rng=rng.getstate(),
                    torch_rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state(),
                ),
                tmp,
            )
            tmp.replace(dest)


if __name__ == "__main__":
    main()
