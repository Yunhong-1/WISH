"""Generate paired dual-phase CT from pretreatment inputs; optionally score factual follow-up."""

import argparse
import csv
import hashlib
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

if not __package__:  # Also allow: python generation/<entry>.py
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "generation"
from .dataset import (
    ARMS, PROMPT_FORMAT, GenerationDataset, condition_text, generated_path, get_loader, pair_seed,
    prepare_volume, write_scan,
)
from .gen_network import IMAGE_HINT_MIN_SIGMA, SEMANTIC_HINT_SCALE, encode_patient, load_components, text_encoder


@dataclass(frozen=True)
class Sampling:
    image_steps: int = 15
    # Semantic lead-in steps precede the joint sampling loop.
    semantic_steps: int = 12
    offset: float = 0.30
    shift: float = 3.0
    vace_scale: float = 1.0
    semantic_scale: float = SEMANTIC_HINT_SCALE
    time_scale: float = 0.0
    image_hint_min_sigma: float = field(default=IMAGE_HINT_MIN_SIGMA, init=False)

    def __post_init__(self):
        if (
            min(self.image_steps, self.semantic_steps) < 1
            or self.shift <= 0
            or not 0 <= self.offset <= 1
        ):
            raise ValueError("Invalid step count, noise shift or offset")


def shifted_sigma_schedule(num_steps, sigma_shift, sigma_min, sigma_max, device):
    if num_steps <= 0:
        raise ValueError(f"num_steps must be positive, got {num_steps}")
    u = torch.linspace(
        float(sigma_max),
        float(sigma_min),
        int(num_steps) + 1,
        device=device,
        dtype=torch.float32,
    )
    s = float(sigma_shift) if sigma_shift is not None else 1.0
    sigmas = s * u / (1.0 - u + s * u)
    sigmas = sigmas.clamp(float(sigma_min), float(sigma_max))
    sigmas[-1] = 0.0
    return sigmas


def flow_euler_step(sample, pred_flow, sigma_now, sigma_next):
    return sample + (float(sigma_next) - float(sigma_now)) * pred_flow


@torch.no_grad()
def decode_ct(vae, latent, dtype):
    with torch.autocast("cuda", dtype=dtype):
        video = vae.decode([latent.to(dtype)])[0]
    return video.float().mean(dim=0)


@torch.no_grad()
def sample_ct(model, vae, cfg, patient, text, seed, settings):
    pre, z_pre = patient["x_pre"], patient["z_pre"]
    if pre.size(0) != 1:
        raise ValueError("Expected one patient and phase per sample")
    device, dtype = pre.device, cfg.param_dtype
    rng = torch.Generator(device=device).manual_seed(int(seed))

    def noise(shape):
        return torch.randn(shape, device=device, dtype=torch.float32, generator=rng)

    # Draw noise in a fixed order for paired treatment simulations.
    z = noise(z_pre.shape[1:])
    x = noise(pre.shape[1:])
    placeholder = noise(x.shape).unsqueeze(0).to(dtype)
    ctx = [v.to(device=device, dtype=dtype) for v in patient["vace_ctx"]]
    sx = shifted_sigma_schedule(settings.image_steps, settings.shift, 0.0001, 0.9999, device)
    sz = (sx - settings.offset).clamp_min(0)
    n = cfg.num_train_timesteps

    def time(sigma):
        return torch.tensor([float(sigma) * n], device=device)

    def advance_semantics(z, now, nxt):
        if nxt >= now:
            return z
        with torch.autocast("cuda", dtype=dtype):
            _, velocity = model(
                x_t=placeholder,
                z_t=z.unsqueeze(0).to(dtype),
                t_x=time(1.0),
                t_z=time(now),
                vace_context=ctx,
                context=text,
                vace_context_scale=0.0,
                z_context_grid=z_pre.to(dtype),
                z_context_scale=settings.semantic_scale,
                main_mode="z",
                use_vace_hints=False,
            )
        return flow_euler_step(z, velocity[0].float(), now, nxt)

    lead = torch.linspace(
        float(sx[0]),
        float(sz[0]),
        settings.semantic_steps + 1,
        dtype=torch.float32,
        device=device,
    ).tolist()
    for now, nxt in zip(lead, lead[1:]):
        z = advance_semantics(z, now, nxt)

    # Threshold the current image noise, not the step index or the semantic noise.
    hint_enabled = (sx[:-1] >= settings.image_hint_min_sigma).tolist()
    sx, sz = sx.tolist(), sz.tolist()
    for i, (now, nxt) in enumerate(zip(sx, sx[1:])):
        enabled = hint_enabled[i]
        # Use the current semantics for the image update, then advance semantics to the next step.
        z_input = z.unsqueeze(0).to(dtype)
        with torch.autocast("cuda", dtype=dtype):
            velocity, _ = model(
                x_t=x.unsqueeze(0).to(dtype),
                z_t=z_input,
                t_x=time(now),
                t_z=time(sz[i]),
                vace_context=ctx,
                context=text,
                vace_context_scale=settings.vace_scale,
                z_context_grid=z_input,
                z_context_scale=settings.semantic_scale if enabled else 0.0,
                x_z_time_scale=settings.time_scale if enabled else 0.0,
                main_mode="x",
                use_vace_hints=True,
            )
        x = flow_euler_step(x, velocity[0].float(), now, nxt)
        z = advance_semantics(z, sz[i], sz[i + 1])
    return decode_ct(vae, x, dtype)


def select_patients(rows, args):
    idx = list(range(len(rows)))
    if args.names_file:
        with open(args.names_file, encoding="utf-8") as stream:
            wanted = {str(v["name"] if isinstance(v, dict) else v) for v in json.load(stream)}
        idx = [i for i in idx if rows[i]["patient_id"] in wanted]
        if not idx:
            raise ValueError("--names-file matched no cases")
    start = args.skip_samples
    return idx[start : start + args.max_samples] if args.max_samples else idx[start:]


def save_figure(path, pre, observed, predicted, mask, num_slices):
    """Show matched axial CTs and changes from baseline on the same colour scale."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    indices = [int(mask.sum((1, 2)).argmax())] if mask.any() else []
    indices.extend(np.linspace(0, len(observed) - 1, num_slices + 2, dtype=int)[1:-1])
    indices = list(dict.fromkeys(indices))[:num_slices]
    fig, axes = plt.subplots(len(indices), 5, squeeze=False, figsize=(15, 3 * len(indices)))
    try:
        for row, z in enumerate(indices):
            pre_z, gt_z, pred_z, roi = [t[z].detach().cpu().numpy() for t in (pre, observed, predicted, mask)]
            gt_change, pred_change = gt_z - pre_z, pred_z - pre_z
            bound = max(1e-6, np.abs(gt_change).max(), np.abs(pred_change).max())
            panels = (("Pre", pre_z, "gray", 1.), ("Observed", gt_z, "gray", 1.),
                      ("Generated", pred_z, "gray", 1.), ("Change: observed", gt_change, "bwr", bound),
                      ("Change: generated", pred_change, "bwr", bound))
            for ax, (label, image, cmap, scale) in zip(axes[row], panels):
                ax.imshow(image, cmap=cmap, vmin=-scale, vmax=scale)
                if cmap == "gray" and roi.min() < .5 < roi.max():
                    ax.contour(roi, levels=[.5], colors="lime", linewidths=.7)
                ax.set_title(f"{label} (z={z})")
                ax.axis("off")
        fig.tight_layout()
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150)
    finally:
        plt.close(fig)


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def input_digest(batch, prompts):
    """Hash the actual normalized CT, binary mask, source geometry and paired prompts, not filenames."""
    digest = hashlib.sha256(json.dumps([batch["phase"], prompts], ensure_ascii=False).encode("utf-8"))
    digest.update(np.asarray(batch["reference"].affine, dtype="<f8").tobytes())
    for key in ("image.pre", "label.pre"):
        array = np.ascontiguousarray(batch[key].numpy(), dtype="<f4")
        digest.update(np.asarray(array.shape, dtype="<i8").tobytes())
        digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("manifest", "ckpt-dir", "dino-path", "weights", "output"):
        p.add_argument("--" + key, required=True)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--steps", type=int, default=Sampling.image_steps)
    p.add_argument("--semantic-steps", type=int, default=Sampling.semantic_steps)
    p.add_argument("--split", help="Optional manifest split; both phases of selected patients are used")
    p.add_argument("--names-file", help="Optional JSON list of patient IDs")
    p.add_argument("--skip-samples", type=int, default=0)
    p.add_argument("--max-samples", type=int, default=0, help="Maximum patients; 0 means all")
    p.add_argument("--diagnostics", action="store_true",
                   help="Also compare the received-regimen prediction with post_A and post_V")
    p.add_argument("--save-vis", action="store_true", help="Save axial previews (requires --diagnostics)")
    p.add_argument("--vis-slices", type=int, default=3)
    args = p.parse_args(argv)
    if min(args.steps, args.semantic_steps, args.vis_slices) < 1:
        p.error("Invalid sampling steps or preview slice count")
    if min(args.skip_samples, args.max_samples) < 0 or (args.save_vis and not args.diagnostics):
        p.error("Patient limits must be nonnegative; --save-vis requires --diagnostics")
    return args


def factual_diagnostic(pred, batch, out_file, *, save_vis, vis_slices):
    # Dataset scans are [1,1,D,H,W] before Wan padding. Score only the acquired slices.
    observed = batch["image.post"][0, 0]
    prediction = pred[:observed.shape[0]]
    if prediction.shape != observed.shape:
        raise ValueError("Predicted CT and factual follow-up have different shapes")
    result = {"sampled_vs_observed_mse": F.mse_loss(prediction.float(), observed.float()).item()}
    if save_vis:
        save_figure(out_file, batch["image.pre"][0, 0], observed, prediction,
                    batch["label.pre"][0, 0], vis_slices)
    return result


@torch.no_grad()
def run(args, device):
    task = "evaluate" if args.diagnostics else "generate"
    dataset = GenerationDataset(args.manifest, task, split=args.split or None)
    indices = select_patients(dataset.rows, args)
    if not indices:
        raise ValueError("No patients matched the selection")
    if args.diagnostics and any(dataset.rows[i]["received"] not in ARMS for i in indices):
        raise ValueError("Diagnostics requires a known received regimen for each selected patient")
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError("Use a new or empty output directory for each generation run")
    settings = Sampling(image_steps=args.steps, semantic_steps=args.semantic_steps)
    model, vae, dino, cfg, _ = load_components(args.ckpt_dir, args.dino_path, device, resume=args.weights)
    encode = text_encoder(args.ckpt_dir, cfg, device, (dataset.rows[i] for i in indices))
    protocol = dict(checkpoint_sha256=file_sha256(args.weights), dino_sha256=file_sha256(args.dino_path),
                    prompt_format=PROMPT_FORMAT)
    records = []
    fingerprints = {}
    for batch in get_loader(dataset, patient_indices=indices):
        patient_id, phase = batch["patient_id"], batch["phase"]
        prompts = [condition_text(batch, arm) for arm in ARMS]
        token = hashlib.sha256(patient_id.encode()).hexdigest()
        fingerprints[f"{token}/{phase}"] = input_digest(batch, prompts)
        pre, mask = (prepare_volume(batch[k], device) for k in ("image.pre", "label.pre"))
        patient = encode_patient(model, vae, dino, cfg, pre, mask)
        seed = pair_seed(args.seed, patient_id, phase)
        # Both runs start at the same noise. Each treatment gets its own semantic and image trajectory.
        for arm, prompt in zip(ARMS, prompts):
            text = encode(prompt)
            pred = sample_ct(model, vae, cfg, patient, text, seed, settings).cpu()
            if not torch.isfinite(pred).all():
                raise ValueError(f"{patient_id}/{phase}/{arm}: nonfinite CT")
            path = generated_path(out, patient_id, arm, phase)
            write_scan(path, pred.numpy(), batch["reference"])
            if args.diagnostics and arm == batch["received"]:
                preview = Path("visuals") / f"{path.parent.name}_{phase}.png"
                record = dict(patient_id=patient_id, phase=phase, received=arm, seed=seed)
                record.update(factual_diagnostic(pred, batch, out / preview, save_vis=args.save_vis,
                                                 vis_slices=args.vis_slices))
                if args.save_vis:
                    record["preview"] = preview.as_posix()
                records.append(record)

    config = dict(seed=args.seed, sampling=asdict(settings), patients=len(indices),
                  input_sha256=fingerprints, **protocol)
    (out / "generation_run.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    if args.diagnostics:
        with (out / "diagnostics.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
        (out / "diagnostic_run.json").write_text(
            json.dumps(dict(config, num_volumes=len(records)), indent=2), encoding="utf-8")


def main(argv=None):
    run(parse_args(argv), torch.device("cuda"))


if __name__ == "__main__":
    main()
