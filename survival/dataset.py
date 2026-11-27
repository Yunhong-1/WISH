"""Survival inputs: Table S3 variables, baseline CT and regimen-specific virtual CT."""
import csv
import hashlib
from pathlib import Path

import numpy as np

PHASES = ("A", "V")
ARMS = ("TACE", "TACE_ICI")
IMAGING = ("pre", "pre-real", "pre-virtual")
CT_SHAPE = (256, 256, 144)  # Registered NIfTI (X, Y, Z).
HU_MIN, HU_MAX = -120., 230.

# Field order is part of the fitted clinical encoder.
CONTINUOUS = ("age","tbil","sodium","alt","ast","ggt","alp","albumin","bun","creatinine",
              "pt","inr","hs_crp","haemoglobin","platelets","nlr","monocytes","afp","cea","ca19_9")
CATEGORIES = {
    "sex": ("female","male"),
    "ecog": ("0","1"),
    "aetiology": ("other","hbv"),
    "bclc": ("a","b","c"),
    "pvtt": ("absent","vp1-2"),
    "ascites": ("absent","mild","moderate-to-severe"),
    "child_pugh": ("a","b"),
}
BINARY = ("sex", "aetiology", "pvtt")
ORDINAL = ("ecog", "bclc", "ascites", "child_pugh")
UNITS = ("years","umol/L","mmol/L","U/L","U/L","U/L","U/L","g/L","mmol/L","umol/L",
         "s","ratio","mg/L","g/L","10^9/L","ratio","10^9/L","ng/mL","ng/mL","U/mL")


def features(row):
    try:
        cont = np.array([float(row[k]) for k in CONTINUOUS], dtype=np.float64)
        cat = []
        for k, choices in CATEGORIES.items():
            value = str(row[k]).strip().lower()
            if value not in choices:
                raise ValueError(f"{k}={value!r}; expected one of {choices}")
            cat.append(choices.index(value))
    except (KeyError, ValueError, TypeError) as e:
        raise ValueError(f"Invalid or missing clinical field for {row.get('patient_id','?')}: {e}") from e
    if not np.isfinite(cont).all():
        raise ValueError("All baseline measurements must be finite")
    return cont, cat


def fit_scaler(rows):
    x = np.stack([features(row)[0] for row in rows])
    sd = x.std(0)
    return {"mean": x.mean(0).tolist(), "std": np.where(sd>0,sd,1.).tolist(),
            "continuous": list(CONTINUOUS), "categorical": list(CATEGORIES)}


def transform(row, state):
    if state["continuous"] != list(CONTINUOUS) or state["categorical"] != list(CATEGORIES):
        raise ValueError("Clinical feature order differs from training")
    x, c = features(row)
    return ((x-state["mean"])/state["std"]).astype(np.float32), np.array(c, dtype=np.int64)


def read_survival_manifest(path, *, fit, imaging="pre-virtual"):
    required = ("patient_id", "pre_A", "pre_V", *CONTINUOUS, *CATEGORIES)
    if imaging not in IMAGING:
        raise ValueError(f"Unknown survival imaging configuration: {imaging}")
    need_received = fit or imaging != "pre-virtual"
    if need_received:
        required += ("received",)
    if imaging == "pre-real":
        required += ("post_A", "post_V")
    if fit:
        required += ("split", "os_months", "event")
    path = Path(path).resolve()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        names = reader.fieldnames or []
        if not names or len(set(names)) != len(names):
            raise ValueError("Missing or duplicate column headers")
        missing = [key for key in required if key not in names]
        if missing:
            raise ValueError(f"survival manifest: missing columns: {', '.join(missing)}")
        rows = list(reader)
    if not rows:
        raise ValueError("Empty manifest")
    ids = set()
    for row in rows:
        patient = row["patient_id"].strip()
        if not patient or patient in ids:
            raise ValueError(f"Missing or duplicate patient_id: {patient!r}")
        ids.add(patient)
        row["patient_id"] = patient
        received = (row.get("received") or "").strip()
        if (need_received or received) and received not in ARMS:
            raise ValueError(f"{patient}: expected actual received regimen TACE or TACE_ICI, got {received!r}")
        row["received"] = received or None
        row["_base"] = path.parent
    return rows


def generated_path(root, patient, arm, phase):
    if arm not in ARMS or phase not in PHASES:
        raise ValueError((arm, phase))
    token = hashlib.sha256(patient.encode()).hexdigest()
    return Path(root) / token / f"{arm}_{phase}.nii.gz"


def read_ct(path, reference=None):
    """Return a registered CT in D,H,W order, scaled to [-1, 1]."""
    import nibabel as nib

    image = nib.load(str(path))
    if image.shape != CT_SHAPE or not np.allclose(image.header.get_zooms()[:3], (1.25, 1.25, 1.), atol=.002):
        raise ValueError(f"{path}: expected registered 256 x 256 x 144, 1.25 x 1.25 x 1 mm")
    if reference is not None and not np.allclose(image.affine, reference.affine, atol=.001, rtol=0):
        raise ValueError(f"{path}: grid does not match the registered pretreatment CT")
    ras = nib.as_closest_canonical(image)
    linear = ras.affine[:3, :3]
    if not np.allclose(linear, np.diag(np.diag(linear)), atol=1e-5, rtol=0):
        raise ValueError(f"{path}: oblique grid; preprocess CT on an axis-aligned grid first")
    if ras.shape != CT_SHAPE:
        raise ValueError(f"{path}: unexpected axis order after RAS orientation")
    data = ras.get_fdata(dtype=np.float32)
    if not np.isfinite(data).all():
        raise ValueError(f"{path}: nonfinite intensity")
    data = (np.clip(data, HU_MIN, HU_MAX) - HU_MIN) * (2 / (HU_MAX - HU_MIN)) - 1
    return np.ascontiguousarray(data.transpose(2, 1, 0)), image


class Cases:
    """Map-style PyTorch dataset; reading a manifest alone does not require PyTorch."""

    def __init__(self, rows, arm, root, scaler, labelled, *, imaging="pre-virtual"):
        if imaging not in IMAGING or arm not in ARMS:
            raise ValueError(f"Unknown imaging configuration or treatment arm: {imaging}, {arm}")
        if imaging == "pre-virtual" and root is None:
            raise ValueError("Pre+Virtual post requires the generated CT directory")
        if imaging != "pre-virtual" and any(r["received"] != arm for r in rows):
            raise ValueError("Prognostic comparators use only the received treatment arm")
        self.imaging = imaging
        self.rows, self.arm, self.root, self.scaler, self.labelled = rows,arm,root,scaler,labelled

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, j):
        import torch

        r = self.rows[j]
        x, cat = transform(r, self.scaler)
        vols, times, reference = [], [], None
        for phase in PHASES:
            key = f"pre_{phase}"
            if not r[key]:
                raise ValueError(f"{r['patient_id']}: missing {key}")
            pre, im = read_ct((r["_base"] / r[key]).resolve(), reference)
            reference = im
            vols.append(pre)
            times.append(0)
            if self.imaging == "pre":
                continue
            if self.imaging == "pre-real":
                key = f"post_{phase}"
                if not r[key]:
                    raise ValueError(f"{r['patient_id']}: missing {key}")
                path = (r["_base"] / r[key]).resolve()
            else:
                path = generated_path(self.root, r["patient_id"], self.arm, phase)
            post, _ = read_ct(path, im)
            vols.append(post)
            times.append(1)
        item = dict(image_rois=torch.from_numpy(np.stack(vols)[:,None]),
                    image_phase_type=torch.tensor(times),
                    image_phase_mask=torch.ones(len(vols), dtype=torch.bool),
                    tab_continuous=torch.from_numpy(x), tab_categorical=torch.from_numpy(cat))
        if self.labelled:
            return item, float(r["os_months"]), int(r["event"])
        return item
