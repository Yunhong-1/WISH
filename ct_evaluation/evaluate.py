"""Score registered CT volumes, or summarize existing scores across five matched seeds."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
import tempfile
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

if __package__:
    from . import metrics as m
else:
    import metrics as m


def write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def wish_rows(path, runs, split, cohort):
    # The native adapter needs only the on-disk CSV and generated filenames.
    path = Path(path).resolve()
    phases = ("A", "V")
    columns = {"pre": "pre", "post": "post", "pre_mask": "mask", "post_mask": "post_mask"}
    required = ["patient_id", "received", *(f"{prefix}_{phase}" for phase in phases
                                           for prefix in columns.values())]
    if split:
        required.append("split")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        names = reader.fieldnames or []
        if not names or len(set(names)) != len(names):
            raise ValueError("Missing or duplicate column headers")
        missing = [key for key in required if key not in names]
        if missing:
            raise ValueError(f"manifest: missing columns: {', '.join(missing)}")
        patients = list(reader)
    if not patients:
        raise ValueError("Empty manifest")
    ids = set()
    for row in patients:
        pid = row["patient_id"].strip()
        if not pid or pid in ids:
            raise ValueError(f"Missing or duplicate patient_id: {pid!r}")
        ids.add(pid)
        row["patient_id"] = pid

    if len({str(seed) for seed, _ in runs}) != len(runs) or len({Path(root).resolve() for _, root in runs}) != len(runs):
        raise ValueError("Each WISH run needs a distinct seed and generated directory")
    for seed, root in runs:
        metadata = Path(root) / "generation_run.json"
        info = json.loads(metadata.read_text(encoding="utf-8")) if metadata.is_file() else {}
        if info.get("seed") is not None and str(info["seed"]) != str(seed):
            raise ValueError(f"Declared WISH seed {seed} differs from generation_run.json in {root}")
        protocol = {k: info.get(k) for k in ("sampling", "checkpoint_sha256", "dino_sha256", "prompt_format", "input_sha256")
                    if info.get("seed") is not None}
        for patient in patients:
            if split and patient["split"] != split:
                continue
            pid, arm = patient["patient_id"], patient["received"].strip()
            if arm not in ("TACE", "TACE_ICI"):
                raise ValueError(f"{pid}: unknown received regimen {arm!r}")
            folder = Path(root) / hashlib.sha256(pid.encode()).hexdigest()
            for phase in phases:
                inputs = {}
                for key, prefix in columns.items():
                    field = f"{prefix}_{phase}"
                    inputs[key] = str((path.parent / patient[field]).resolve()) if patient[field] else ""
                yield dict(case_id=f"{pid}/{phase}", patient_id=pid, phase=phase, method="WISH",
                           cohort=cohort, seed=str(seed), received=arm, _wish=True, _protocol=protocol, **inputs,
                           prediction=str((folder / f"{arm}_{phase}.nii.gz").resolve()))


def load_manifest(path, runs=None, split=None, cohort='cohort'):
    path = Path(path).resolve()
    if runs:
        rows = list(wish_rows(path, runs, split, cohort))
    else:
        with path.open(newline='', encoding='utf-8-sig') as f:
            rows = list(csv.DictReader(f))
        if any("patient_id" in r and "prediction" not in r for r in rows):
            raise ValueError("WISH patient manifest requires --wish-run SEED GENERATED_DIR")
    if not rows:
        raise ValueError('Manifest is empty')
    seen = set()
    missing_inputs = []
    for row in rows:
        row['_wish'] = bool(runs)
        row['cohort'] = (row.get('cohort') or '').strip() or cohort
        for key in ('case_id', 'method', 'seed'):
            if not row.get(key, '').strip():
                raise ValueError(f'Missing {key} in manifest')
        identity = tuple(row[k] for k in ('cohort', 'method', 'seed', 'case_id'))
        if identity in seen:
            raise ValueError(f'Duplicate method/seed/case: {identity}')
        seen.add(identity)
        required = {'pre', 'post', 'prediction'}
        if runs:
            required.update(('pre_mask', 'post_mask'))
        for key in ('pre', 'post', 'prediction', 'pre_mask', 'post_mask', 'pred_mask'):
            if (row.get(key) or '').strip():
                value = Path(row[key]).expanduser()
                row[key] = str(value if value.is_absolute() else path.parent / value)
                if Path(row[key]).is_file():
                    continue
            elif key not in required:
                continue
            missing_inputs.append(f"cohort={row['cohort']} method={row['method']} seed={row['seed']} "
                                  f"case={row['case_id']} patient={row.get('patient_id', '')} "
                                  f"phase={row.get('phase', '')} regimen={row.get('received', '')} field={key}")
    if missing_inputs:
        raise FileNotFoundError("Missing evaluation inputs (no scores calculated):\n" + "\n".join(missing_inputs))
    return rows


def load_case(row):
    """Require an explicit common voxel grid; never guess axes or resample."""
    import nibabel as nib

    arrays = {}
    source = nib.load(row['post'])
    native = row.get('_wish', False)
    ref = nib.as_closest_canonical(source) if native else source
    if len(ref.shape) != 3:
        raise ValueError('Expected 3D NIfTI files')
    # Require a canonical axis-aligned RAS grid; the final voxel axis is depth.
    linear = ref.affine[:3, :3]
    if nib.aff2axcodes(ref.affine) != ('R', 'A', 'S') or not np.allclose(
        linear, np.diag(np.diag(linear)), atol=1e-5, rtol=0
    ):
        raise ValueError('Inputs must be pre-aligned axis-aligned RAS NIfTI volumes')
    for key in ('pre', 'post', 'prediction', 'pre_mask', 'post_mask', 'pred_mask'):
        if not row.get(key):
            continue
        image = nib.load(row[key])
        if image.shape != source.shape or not np.allclose(image.affine, source.affine, atol=1e-4, rtol=0):
            raise ValueError(f'{key}: shape/affine differs from post CT')
        if native:
            image = nib.as_closest_canonical(image)
        array = image.get_fdata(dtype=np.float32)
        if not np.isfinite(array).all():
            raise ValueError(f'{key}: non-finite values')
        if key.endswith('mask'):
            if not np.isin(array, [0, 1]).all():
                raise ValueError(f'{key}: expected binary 0/1 mask')
        arrays[key] = np.ascontiguousarray(np.moveaxis(array, -1, 0))
    return arrays, ref


def fid_score(real, fake, device):
    import torch_fidelity
    # Fail explicitly when requested features/weights are unavailable.
    if min(len(list(real.glob('*.png'))), len(list(fake.glob('*.png')))) < 2:
        raise ValueError('FID needs at least two exported slices per group')
    values = torch_fidelity.calculate_metrics(
        input1=str(real), input2=str(fake), cuda=device.type == 'cuda',
        isc=False, fid=True, kid=False, verbose=False,
    )
    return float(values['frechet_inception_distance'])


def export_fid(cache, group, region, index, pre, gt, pred, mask, pad):
    from PIL import Image

    gid = hashlib.sha256(json.dumps(group).encode()).hexdigest()
    directory = cache / gid / region
    indices = m.fid_slice_indices(gt, pre, 32) if mask is None else m.roi_slice_indices(mask, 16)
    for volume, name in ((gt, "real"), (pred, "fake")):
        dest = directory / name
        dest.mkdir(parents=True, exist_ok=True)
        for j, z in enumerate(indices):
            if mask is None:
                rgb = m.gray_rgb_uint8(volume[z])
            else:
                crop = m.crop_2d_to_mask_bbox(volume[z], mask[z], pad)
                rgb = m.slice_to_resized_rgb_uint8(crop, 256, -1., 1.)
            Image.fromarray(rgb).save(dest / f"{index:06d}_{j:03d}.png")
    return directory


def evaluate(args):
    import nibabel as nib

    runs = getattr(args, "wish_run", None)
    rows = load_manifest(args.manifest, runs, getattr(args, "split", None),
                         getattr(args, "cohort", "cohort"))
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError('Output directory must be empty to prevent stale/mixed results')
    device = torch.device(args.device)
    if device.type == "cuda":
        device = torch.device("cuda", torch.cuda.current_device() if device.index is None else device.index)
        torch.cuda.set_device(device)
    if args.sam:
        if not args.sam_checkpoint or not args.sam_adapter:
            raise ValueError('--sam requires --sam-checkpoint and --sam-adapter')
        if any(row.get('pred_mask') for row in rows):
            raise ValueError('Use either --sam or pred_mask, not both')
        if any(not row.get('post_mask') for row in rows):
            raise ValueError('--sam requires post_mask for each case')
        if __package__:
            from .sam_inference import load_model, predict
        else:
            from sam_inference import load_model, predict
        net = load_model(args.sam_checkpoint, args.sam_adapter, device, args.sam_rank)
    case_rows, roi_rows, fid_rows, fid_members = [], [], [], []
    fid_counts = {}
    groups = {}
    with tempfile.TemporaryDirectory(prefix="ct_eval_") as temporary:
        for i, row in enumerate(rows):
            arrays, reference = load_case(row)
            identity = {k: row[k] for k in ("cohort", "case_id", "method", "seed", "patient_id", "phase")
                        if row.get(k)}
            group = tuple(row[k] for k in ("cohort", "method", "seed"))
            local_only = row["method"].casefold() in {"difftumor", "pixel2cancer"}
            clipped = {k: np.clip(arrays[k], args.hu_min, args.hu_max) for k in ("pre", "post", "prediction")}
            pre, gt, pred = [((clipped[k] - args.hu_min) / (args.hu_max - args.hu_min) * 2 - 1)
                             for k in ("pre", "post", "prediction")]
            result = dict(identity)
            if args.lpips and not local_only:
                result["lpips"] = m.metric_lpips_volume(pred, gt, device)
            mask = arrays.get("pre_mask")
            if mask is not None:
                roi_rows.append(dict(identity, roi="pre_mask",
                                     **m.roi_metrics(pre, gt, pred, mask, device, args.lpips, args.roi_pad)))
            if "post_mask" in arrays:
                lesion_hu = clipped if args.lesion_hu_source == "windowed" else arrays
                result.update(m.lesion_metrics(lesion_hu["post"], lesion_hu["prediction"],
                                               arrays["post_mask"], args.iodine_threshold))
            if args.sam:
                # Preserve the trained segmenter's historical input window and axis convention.
                arrays["pred_mask"] = predict(clipped["prediction"], net, device)
                relative = f"sam_masks/{i:06d}.nii.gz"
                (out / "sam_masks").mkdir(exist_ok=True)
                im = nib.Nifti1Image(np.moveaxis(arrays["pred_mask"], 0, -1), reference.affine)
                if row.get("_wish"):
                    source = nib.load(row["post"])
                    target = nib.orientations.io_orientation(source.affine)
                    ras = nib.orientations.io_orientation(reference.affine)
                    im = im.as_reoriented(nib.orientations.ornt_transform(ras, target))
                nib.save(im, out / relative)
                result["sam_mask_file"] = relative
            if "pred_mask" in arrays:
                if "post_mask" not in arrays:
                    raise ValueError("pred_mask requires post_mask")
                result.update({f"seg_{k}": v for k, v in
                               m.dice_iou_rvd(arrays["pred_mask"], arrays["post_mask"]).items()})
            if args.fid:
                regions = {} if local_only else {"full": None}
                if mask is not None and mask.any():
                    regions["pre_mask"] = mask
                for region, roi in regions.items():
                    fid_key = group + (region,)
                    groups[fid_key] = export_fid(
                        Path(temporary), group, region, i, pre, gt, pred, roi, args.roi_pad)
                    fid_members.append(dict(identity, region=region))
                    fid_counts[fid_key] = fid_counts.get(fid_key, 0) + 1
            if result.keys() == identity.keys() and mask is None and not (args.fid and not local_only):
                raise ValueError(f"{row['case_id']}: no applicable metrics; supply masks or enable perceptual metrics")
            case_rows.append(result)
            print(f"[{i+1}/{len(rows)}] {group}: {row['case_id']}", flush=True)

        for (cohort, method, seed, region), directory in sorted(groups.items()):
            fid_rows.append(dict(cohort=cohort, method=method, seed=seed, region=region,
                                 n_volumes=fid_counts[cohort, method, seed, region],
                                 fid=fid_score(directory / "real", directory / "fake", device)))
    write_csv(out / "per_case.csv", case_rows)
    write_csv(out / "roi_per_case.csv", roi_rows)
    write_csv(out / "fid_per_seed.csv", fid_rows)
    write_csv(out / "fid_members.csv", fid_members)
    # Persist reproducibility settings, but not paths to private cohorts or checkpoints.
    config = {k: v for k, v in vars(args).items()
              if k not in {"manifest", "output", "sam_checkpoint", "sam_adapter", "wish_run"}}
    config["manifest_sha256"] = hashlib.sha256(Path(args.manifest).read_bytes()).hexdigest()
    protocols = {run_key(r): r.get("_protocol") if r["_wish"] else None for r in rows}
    config["runs"] = [dict(cohort=c, method=meth, seed=s, generation_protocol=protocols[c, meth, s])
                      for c, meth, s in sorted(protocols)]
    config["versions"] = {"numpy": np.__version__, "torch": torch.__version__, "nibabel": nib.__version__}
    (out / "run_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


PAPER_SEEDS = 5
FID_METRICS = {"full": "fid", "pre_mask": "roi_fid"}
AUDIT_FIELDS = ("cohort", "method", "metric", "seed", "reason", "patient_id", "phase", "case_id", "valid_in_seeds", "detail")


def audit_protocols(directory, seeds):
    """Only native WISH runs record the protocol; never infer it from a checkpoint filename."""
    path = directory / "run_config.json"
    entries = json.loads(path.read_text(encoding="utf-8")).get("runs", []) if path.is_file() else []
    protocols = {run_key(r): r.get("generation_protocol") or {} for r in entries}
    issues = defaultdict(list)
    required_sampling = {"image_steps", "semantic_steps", "offset", "shift", "vace_scale",
                         "semantic_scale", "time_scale", "image_hint_min_sigma"}
    for group, run_seeds in seeds.items():
        if group[1].casefold() != "wish":
            continue
        fields = defaultdict(dict)
        for seed in sorted(run_seeds):
            p = protocols.get((*group, seed), {})
            sampling = p.get("sampling") or {}
            missing = []
            for key in sorted(required_sampling | sampling.keys()):
                value = sampling.get(key)
                if type(value) not in (int, float) or not np.isfinite(value):
                    missing.append("sampling." + key)
                else:
                    fields["sampling." + key][seed] = value
            for key in ("checkpoint_sha256", "dino_sha256", "prompt_format"):
                value = p.get(key)
                if (not isinstance(value, str) or not value.strip()
                        or (key.endswith("sha256") and not re.fullmatch(r"[0-9a-f]{64}", value))):
                    missing.append(key)
                else:
                    fields[key][seed] = value
            if missing:
                issues[group].append(dict(seed=seed, reason="generation_protocol_unverified",
                                          detail=", ".join(missing)))
        for name, values in fields.items():
            extra_field = name.startswith("sampling.") and name[9:] not in required_sampling
            if len(set(values.values())) > 1 or (extra_field and set(values) != run_seeds):
                for seed, value in values.items():
                    issues[group].append(dict(seed=seed, reason="generation_protocol_mismatch",
                                              detail=f"{name}={value}"))
    return issues, protocols


def audit_inputs(group, metric, seeds, members, protocols):
    """Verify only volumes that contributed a finite score (or slices to this FID)."""
    if group[1].casefold() != "wish":
        return []
    fingerprints = defaultdict(dict)
    errors = []
    for seed in sorted(seeds):
        recorded = protocols.get((*group, seed), {}).get("input_sha256") or {}
        for patient, phase in sorted(members.get((*group, seed, metric), ())):
            token = hashlib.sha256(patient.encode()).hexdigest()
            value = recorded.get(f"{token}/{phase}")
            if isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value):
                fingerprints[patient, phase][seed] = value
            else:
                errors.append(dict(seed=seed, patient_id=patient, phase=phase, reason="generation_input_unverified"))
    for (patient, phase), values in fingerprints.items():
        if len(set(values.values())) > 1:
            for seed, value in values.items():
                errors.append(dict(seed=seed, patient_id=patient, phase=phase,
                                   reason="generation_input_mismatch", detail=value))
    return errors


def read_table(path, *, allow_empty=False):
    with path.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if not rows and not allow_empty:
        raise ValueError(f"Empty metrics table: {path.name}")
    return rows


def finite_values(values):
    finite = np.asarray(values, dtype=float)
    return finite[np.isfinite(finite)]


def run_key(row):
    seed = row["seed"].strip()
    if not seed:
        raise ValueError("Missing seed")
    try:
        seed = str(int(seed))  # 001 and 1 are the same numerical generation seed.
    except ValueError:
        pass  # Baseline manifests can use nonnumerical run labels.
    return row.get("cohort") or "cohort", row["method"], seed


def add_member(members, issues, key, row):
    pair = ((row.get("patient_id") or "").strip(), (row.get("phase") or "").strip())
    volume = row.get("case_id", "")
    if not all(pair):
        issues[key].append(("missing_patient_or_phase", *pair, volume))
    elif pair in members[key]:
        issues[key].append(("duplicate_patient_phase", *pair, volume))
    else:
        members[key].add(pair)


def audit_metric(cohort, method, metric, seeds, means, members, issues):
    rows = []

    def flag(seed, reason, patient="", phase="", case="", valid_in=""):
        rows.append(dict(cohort=cohort, method=method, metric=metric, seed=seed, reason=reason,
                         patient_id=patient, phase=phase, case_id=case, valid_in_seeds=valid_in))

    if len(seeds) != PAPER_SEEDS:
        flag("", "expected_5_seeds_got_" + str(len(seeds)))
    union = set().union(*(members.get((cohort, method, s, metric), set()) for s in seeds))
    for seed in sorted(seeds):
        key = (cohort, method, seed, metric)
        if seed not in means:
            flag(seed, "missing_seed_metric")
        elif not np.isfinite(means[seed]):
            flag(seed, "nonfinite_seed_mean")
        problems = issues.get(key, ())
        for problem in problems:
            flag(seed, *problem)
        # A gap in a partial FID roster is not evidence of a missing real scan.
        known = members.get(key, set())
        unverified = any(p[0] == "fid_members_unverified" for p in problems)
        if unverified and not known:
            continue
        reason = "not_in_incomplete_fid_roster" if unverified else "missing_valid_patient_phase"
        for patient, phase in sorted(union - known):
            present = [s for s in sorted(seeds) if (patient, phase) in members.get((cohort, method, s, metric), ())]
            flag(seed, reason, patient, phase, valid_in=",".join(present))
    return rows


def paired_tests(values):
    """Optional exploratory tests: average within patient, then compare shared patients."""
    from scipy.stats import wilcoxon
    results = []
    for (cohort, metric), methods in sorted(values.items()):
        family = []
        for a, b in combinations(sorted(methods), 2):
            left, right = methods[a], methods[b]
            differences = []
            for patient in sorted(left.keys() & right.keys()):
                x, y = left[patient], right[patient]
                # Both methods must have exactly the same seed and volume observations.
                if x.keys() == y.keys() and all(np.isfinite([*x.values(), *y.values()])):
                    differences.append(np.mean(list(x.values())) - np.mean(list(y.values())))
            p = float("nan")
            if differences:
                p = float(wilcoxon(differences).pvalue) if np.any(differences) else 1.
            family.append(dict(cohort=cohort, metric=metric, method_a=a, method_b=b,
                               n_a=len(left), n_b=len(right), n_pairs=len(differences), p_value=p,
                               mean_difference=float(np.mean(differences)) if differences else float("nan")))
        valid = sorted((r for r in family if np.isfinite(r["p_value"])), key=lambda r: r["p_value"])
        previous = 0.
        for i, r in enumerate(valid):
            previous = max(previous, min(1., r["p_value"] * (len(valid) - i)))
            r["p_holm"] = previous
        results.extend(family)
    return results


def summarize(input_path, output, *, paired=False):
    path = Path(input_path)
    if path.is_dir():
        tables = [path / name for name in ("per_case.csv", "roi_per_case.csv", "fid_per_seed.csv")
                  if (path / name).is_file()]
    else:
        tables = [path]
    if not tables:
        raise ValueError("No evaluation tables found")
    by_run = defaultdict(list)
    fid = {}
    fid_counts = {}
    members, issues = defaultdict(set), defaultdict(list)
    seeds = defaultdict(set)
    cases = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    seen = set()
    for table in tables:
        for row in read_table(table):
            group = run_key(row)
            seeds[group[:2]].add(group[2])
            if "region" in row and "fid" in row:
                metric = FID_METRICS[row["region"]]
                key = (*group, metric)
                if key in fid:
                    raise ValueError(f"Duplicate run-level FID: {key}")
                fid[key] = float(row["fid"])
                fid_counts[key] = int(row["n_volumes"]) if row.get("n_volumes") else None
                continue
            local = "roi" in row
            if local and row["roi"] != "pre_mask":
                raise ValueError("Expected the pretreatment lesion ROI, not an experimental crop")
            volume = row["case_id"]
            key = (*group, local, volume)
            if key in seen:
                raise ValueError(f"Duplicate volume: {key}")
            seen.add(key)
            for metric in (m.ROI_METRICS if local else m.CASE_METRICS):
                if row.get(metric) in (None, ""):
                    continue
                value = float(row[metric])
                by_run[(*group, metric)].append(value)
                if np.isfinite(value):
                    add_member(members, issues, (*group, metric), row)
                if paired:
                    patient = row.get("patient_id") or volume
                    cases[(group[0], metric)][group[1]][patient][(group[2], volume)] = value
    if fid:
        roster = (path if path.is_dir() else path.parent) / "fid_members.csv"
        recorded = defaultdict(int)
        if roster.is_file():
            for row in read_table(roster, allow_empty=True):
                key = (*run_key(row), FID_METRICS[row["region"]])
                if key in fid:
                    add_member(members, issues, key, row)
                    recorded[key] += 1
        for key, expected in fid_counts.items():
            if not recorded[key] or recorded[key] != expected:
                issues[key].append(("fid_members_unverified", "", "", ""))
    per_run, across = [], defaultdict(dict)
    for cohort, method, seed, metric in sorted(by_run.keys() | fid.keys()):
        key = (cohort, method, seed, metric)
        if key in fid:
            # Already pooled over slices for this cohort and seed. Never average per-case FIDs.
            stats = dict(mean=fid[key], n_total=None, n_finite=None)
        else:
            values = by_run[key]
            valid = finite_values(values)
            stats = dict(mean=float(valid.mean()) if valid.size else float("nan"),
                         n_total=len(values), n_finite=len(valid))
        per_run.append(dict(cohort=cohort, method=method, seed=seed, metric=metric, **stats))
        across[(cohort, method, metric)][seed] = stats["mean"]
    protocol_issues, protocols = audit_protocols(path if path.is_dir() else path.parent, seeds)
    final, audit = [], []
    for (cohort, method, metric), means in sorted(across.items()):
        valid = finite_values(list(means.values()))
        run_seeds = seeds[(cohort, method)]
        n_runs = len(run_seeds)
        problems = audit_metric(cohort, method, metric, run_seeds, means, members, issues)
        problems.extend(dict(cohort=cohort, method=method, metric=metric, **p)
                        for p in protocol_issues[cohort, method] + audit_inputs(
                            (cohort, method), metric, run_seeds, members, protocols))
        audit.extend(problems)
        status = ";".join(sorted({r["reason"] for r in problems})) or "ok"
        final.append(dict(cohort=cohort, method=method, metric=metric, n_seeds=n_runs,
                          n_finite_seeds=len(valid), mean=float(valid.mean()) if valid.size else float("nan"),
                          std=float(valid.std(ddof=1)) if not problems else None, sd_status=status))
    if not final:
        raise ValueError("No manuscript metric columns were found")
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError("Summary output directory must be empty")
    write_csv(out / "per_seed.csv", per_run)
    write_csv(out / "mean_std.csv", final)
    with (out / "seed_mismatches.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=AUDIT_FIELDS)
        writer.writeheader()
        writer.writerows(audit)
    if paired:
        write_csv(out / "paired_tests.csv", paired_tests(cases))

def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    # Existing image-scoring commands that start with --manifest still work.
    if argv and argv[0].startswith("-") and argv[0] not in ("-h", "--help"):
        argv.insert(0, "score")
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    summary = commands.add_parser("summarize", help="Audit patients and phases and summarize saved scores")
    summary.add_argument("--input", required=True, help="Evaluation directory or metric table")
    summary.add_argument("--output", required=True, help="New or empty summary directory")
    summary.add_argument("--paired-tests", action="store_true", help="Exploratory paired tests, not FID")
    parser = commands.add_parser("score", help="Score registered CT images from a manifest")
    parser.add_argument('--manifest', required=True, help='Explicit volume CSV or, with --wish-run, WISH patient CSV')
    parser.add_argument('--output', required=True, help='Empty output directory')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--hu-min', type=float, default=-120.)
    parser.add_argument('--hu-max', type=float, default=230.)
    parser.add_argument('--iodine-threshold', type=float, default=90.)
    parser.add_argument('--lesion-hu-source', choices=('windowed', 'input'), default='windowed',
                        help='Default: preserve the original HU window; input uses HU as stored in the NIfTI')
    parser.add_argument('--roi-pad', type=int, default=8)
    parser.add_argument('--lpips', action='store_true')
    parser.add_argument('--fid', action='store_true')
    parser.add_argument('--sam', action='store_true', help='Run bundled TD-SAM on each prediction')
    parser.add_argument('--sam-checkpoint', help='SAM ViT-B base checkpoint')
    parser.add_argument('--sam-adapter', help='Fact-TT adapter checkpoint')
    parser.add_argument('--sam-rank', type=int, default=128)
    parser.add_argument('--wish-run', action='append', nargs=2, metavar=('SEED', 'GENERATED_DIR'),
                        help='Read a WISH patient manifest; repeat once per generation seed')
    parser.add_argument('--split', help='Optional WISH manifest split; never inferred from paths')
    parser.add_argument('--cohort', default='cohort', help='Cohort label for a single-cohort manifest')
    args = cli.parse_args(argv)
    if args.command == "summarize":
        summarize(args.input, args.output, paired=args.paired_tests)
        return
    if not args.wish_run and args.split:
        parser.error('--split is only valid with --wish-run')
    if args.hu_max <= args.hu_min or not args.hu_min < args.iodine_threshold <= args.hu_max:
        parser.error('Require hu_min < hu_max and iodine threshold inside that interval')
    if args.roi_pad < 0 or args.sam_rank <= 0:
        parser.error('Invalid padding or rank')
    evaluate(args)


if __name__ == '__main__':
    main()
