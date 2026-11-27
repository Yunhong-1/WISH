"""Patient CSV, phase samples and registered CT geometry for WISH generation."""
import csv
import hashlib
from pathlib import Path

import numpy as np

PHASES = ("A", "V")
ARMS = ("TACE", "TACE_ICI")
CT_SHAPE = (256, 256, 144)  # NIfTI X,Y,Z
HU_MIN, HU_MAX = -120., 230.

REGIMEN_TEXT = {
    "TACE": "TACE alone",
    "TACE_ICI": "TACE combined with immune checkpoint inhibitors and antiangiogenic agents",
}
PROMPT_FORMAT = "regimen-first-v1"

PRE = ("pre_A", "pre_V")
MASK = ("mask_A", "mask_V")
POST = ("post_A", "post_V")
_GENERATOR_INPUTS = ("patient_id", *PRE, *MASK, "treatment_template")
REQUIRED_COLUMNS = {
    "generate": _GENERATOR_INPUTS,
    "train_generator": (*_GENERATOR_INPUTS, "received", "split", *POST),
    "evaluate": (*_GENERATOR_INPUTS, "received", *POST),
}


class GenerationDataset:
    """Read one registered phase per sample, with one manifest row per patient."""

    def __init__(self, manifest, task, *, split=None):
        required = list(REQUIRED_COLUMNS[task])
        if split is not None and "split" not in required:
            required.append("split")
        rows = read_rows(manifest, required, label=task)
        self.rows = rows if split is None else [r for r in rows if r["split"] == split]
        self.task = task

    def __len__(self):
        return len(self.rows) * len(PHASES)

    def __getitem__(self, index):
        import nibabel as nib

        patient, slot = divmod(index, len(PHASES))
        row = self.rows[patient]
        # Check both phases against the same patient's arterial reference.
        reference = nib.load(str(field_path(row, "pre_A"))) if slot else None
        return self.read_phase(row, PHASES[slot], reference)

    def read_phase(self, row, phase, reference=None):
        """Load a phase and check its grid against the supplied reference."""
        import torch

        if phase not in PHASES:
            raise ValueError(f"Unknown imaging phase: {phase!r}")
        pre, im = scan(field_path(row, "pre_" + phase), reference)
        mask, _ = scan(field_path(row, "mask_" + phase), im, mask=True)
        if not mask.any():
            raise ValueError(f"{row['patient_id']}/{phase}: empty pretreatment lesion")
        batch = {
            "patient_id": row["patient_id"],
            "treatment_template": row["treatment_template"],
            "phase": phase,
            "reference": im,
            "image.pre": torch.from_numpy(pre)[None, None],
            "label.pre": torch.from_numpy(mask)[None, None],
        }
        if self.task != "generate":
            post, _ = scan(field_path(row, "post_" + phase), im)
            batch["image.post"] = torch.from_numpy(post)[None, None]
            batch["received"] = row["received"]
        return batch


def get_loader(dataset, *, patient_indices=None):
    """Iterate over both phases of each selected patient in manifest order."""
    import torch
    from torch.utils.data import DataLoader

    sampler = None
    if patient_indices is not None:
        sampler = [p * len(PHASES) + j for p in patient_indices for j in range(len(PHASES))]
    # Samples are already batched; do not advance the model RNG when iterating.
    return DataLoader(dataset, batch_size=None, sampler=sampler, generator=torch.Generator())


def condition_text(row, arm):
    template = (row.get("treatment_template") or "").strip()
    if template.count("{regimen}") != 1:
        raise ValueError(
            f"{row['patient_id']}: reviewed template must contain exactly one {{regimen}}"
        )
    before, _, after = template.partition("{regimen}")
    regimen = REGIMEN_TEXT[arm]
    filled = before + regimen + after
    if before.strip().casefold() in ("", "regimen:", "planned regimen:", "treatment:"):
        return filled
    # Preserve the reviewed wording of older templates, even when T5 truncates their tail.
    return f"Regimen: {regimen}. {filled}"


def prepare_volume(volume, device, depth=145):
    """Phase samples provide [B,C,D,H,W]; Wan expects [B,D,C,H,W]."""
    import torch

    if hasattr(volume, "as_tensor"):
        volume = volume.as_tensor()
    if volume.ndim != 5 or volume.shape[1] != 1:
        raise ValueError(f"Expected single-channel CT/mask, got {tuple(volume.shape)}")
    x = volume.to(device, dtype=torch.float32).transpose(1, 2).contiguous()
    if depth <= 0 or x.shape[1] == depth:
        return x
    if x.shape[1] > depth:
        start = (x.shape[1] - depth) // 2
        return x[:, start : start + depth]
    return torch.cat((x, x.new_zeros(x.size(0), depth - x.size(1), *x.shape[2:])), dim=1)


def pair_seed(seed, patient, phase):
    # Omit regimen from the seed so paired simulations start with the same noise.
    if phase not in PHASES:
        raise ValueError(f"Unknown imaging phase: {phase!r}")
    key = f"{int(seed)}:{patient}:{phase}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "little") % (2**63-1)


def read_rows(path, required, *, label="manifest"):
    path = Path(path).resolve()
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        names = reader.fieldnames or []
        if not names or len(set(names)) != len(names):
            raise ValueError("Missing or duplicate column headers")
        missing = [k for k in required if k not in names]
        if missing:
            raise ValueError(f"{label}: missing columns: {', '.join(missing)}")
        rows = list(reader)
    ids = set()
    for r in rows:
        patient = r.get("patient_id", "").strip()
        if not patient or patient in ids:
            raise ValueError(f"Missing or duplicate patient_id: {patient!r}")
        ids.add(patient)
        r["patient_id"] = patient
        r["_base"] = path.parent
    if not rows:
        raise ValueError("Empty manifest")
    return rows


def field_path(row, key):
    value = row.get(key, "")
    if not value:
        raise ValueError(f"{row['patient_id']}: missing {key}")
    return (row["_base"] / value).resolve()


def generated_path(root, patient, arm, phase):
    if arm not in ARMS or phase not in PHASES:
        raise ValueError((arm, phase))
    token = hashlib.sha256(patient.encode()).hexdigest()
    return Path(root) / token / f"{arm}_{phase}.nii.gz"


def scan(path, reference=None, mask=False):
    import nibabel as nib

    im = nib.load(str(path))
    if im.shape != CT_SHAPE or not np.allclose(im.header.get_zooms()[:3], (1.25, 1.25, 1.), atol=.002):
        raise ValueError(f"{path}: expected registered 256 x 256 x 144, 1.25 x 1.25 x 1 mm")
    if reference is not None and not np.allclose(im.affine, reference.affine, atol=.001, rtol=0):
        raise ValueError(f"{path}: grid does not match the registered pretreatment CT")
    ras = nib.as_closest_canonical(im)
    linear = ras.affine[:3, :3]
    if not np.allclose(linear, np.diag(np.diag(linear)), atol=1e-5, rtol=0):
        raise ValueError(f"{path}: oblique grid; preprocess CT and mask on an axis-aligned grid first")
    if ras.shape != CT_SHAPE:
        raise ValueError(f"{path}: unexpected axis order after RAS orientation")
    data = ras.get_fdata(dtype=np.float32)
    if not np.isfinite(data).all():
        raise ValueError(f"{path}: nonfinite intensity")
    if mask:
        data = (data > .5).astype(np.float32)
    else:
        data = (np.clip(data, HU_MIN, HU_MAX) - HU_MIN) * (2 / (HU_MAX-HU_MIN)) - 1
    return np.ascontiguousarray(data.transpose(2, 1, 0)), im


def write_scan(path, prediction, reference):
    """Undo the model-only depth padding and RAS orientation; write actual HU."""
    import nibabel as nib
    from nibabel.orientations import axcodes2ornt, io_orientation, ornt_transform, apply_orientation
    pred = np.asarray(prediction, dtype=np.float32)
    if pred.shape not in ((144, 256, 256), (145, 256, 256)) or not np.isfinite(pred).all():
        raise ValueError(f"Invalid decoder output: {pred.shape}")
    hu = (np.clip(pred[:144], -1, 1) + 1) * ((HU_MAX-HU_MIN)/2) + HU_MIN
    to_source = ornt_transform(axcodes2ornt(("R","A","S")), io_orientation(reference.affine))
    data = apply_orientation(hu.transpose(2, 1, 0), to_source)
    # Start with a clean header: preserve spatial geometry, not text, extensions or identifying metadata.
    out = nib.Nifti1Image(data, reference.affine)
    out.header.set_xyzt_units(reference.header.get_xyzt_units()[0])
    out.header.set_zooms(reference.header.get_zooms()[:3])
    for key in ("qform","sform"):
        matrix, code = getattr(reference, "get_"+key)(coded=True)
        getattr(out, "set_"+key)(matrix, int(code))
    out.header.set_slope_inter(1., 0.)
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(out, str(path))
