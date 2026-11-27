"""Prepare, register, and resize CT/mask pairs.

Inputs must already be de-identified, including DICOM headers, NIfTI
metadata and identifiers burned into the pixels. Registration and resizing
are not de-identification steps; QA images can retain visible labels.

The prepare stage produces RAS-oriented 320 x 320 x 144 images at 1 mm
spacing. The register stage aligns prepared CT/mask pairs to pretreatment
arterial CT using DEEDS. The finalize stage resizes the full field to
256 x 256 x 144 and saves CT as int16 HU clipped to [-120, 230].
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
from itertools import product
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import SimpleITK as sitk


WORK_SPACING = (1.0, 1.0, 1.0)
WORK_SIZE = (320, 320, 144)
WORK_HU = (-175, 600)
FINAL_SIZE = (256, 256, 144)
MODEL_HU = (-120, 230)
LEVEL_SCHEDULE = "6x5x4x3"
QA_CLIP_RANGE = (-1000, 1000)


def ascii_temporary_directory() -> tempfile.TemporaryDirectory:
    """Use ASCII paths for image I/O libraries with limited Unicode support."""
    if not str(Path(tempfile.gettempdir()).resolve()).isascii():
        raise ValueError("Set TMP/TEMP to an ASCII-only temporary directory.")
    return tempfile.TemporaryDirectory(prefix="ct_preprocessing_")


def read_image_robust(path: str | Path) -> sitk.Image:
    """Read an image file or one DICOM series through an ASCII temporary path.

    DICOM directories must contain a single CT series.
    """
    source = Path(path)
    with ascii_temporary_directory() as temporary:
        work = Path(temporary)
        if source.is_dir():
            for index, item in enumerate(source.iterdir()):
                if item.is_file():
                    shutil.copy2(item, work / f"slice_{index}{item.suffix}")
            reader = sitk.ImageSeriesReader()
            series = reader.GetGDCMSeriesIDs(str(work)) or ()
            if len(series) != 1:
                raise ValueError("Expected exactly one readable DICOM series per input directory.")
            filenames = reader.GetGDCMSeriesFileNames(str(work), series[0])
            reader.SetFileNames(filenames)
            return reader.Execute()
        staged = work / f"image{''.join(source.suffixes)}"
        shutil.copy2(source, staged)
        return sitk.ReadImage(str(staged))


def write_image_robust(image: sitk.Image, output: str | Path) -> None:
    """Write compressed NIfTI through an ASCII temporary path."""
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with ascii_temporary_directory() as temporary:
        staged = Path(temporary) / "image.nii.gz"
        sitk.WriteImage(image, str(staged), True)
        shutil.copy2(staged, destination)


def same_geometry(a: sitk.Image, b: sitk.Image) -> bool:
    return (
        a.GetSize() == b.GetSize()
        and np.allclose(a.GetSpacing(), b.GetSpacing(), atol=1e-3, rtol=0)
        and np.allclose(a.GetOrigin(), b.GetOrigin(), atol=1e-2, rtol=0)
        and np.allclose(a.GetDirection(), b.GetDirection(), atol=1e-4, rtol=0)
    )


def resample_pair_to_isotropic(
    ct: sitk.Image, mask: sitk.Image, *, mask_in_ct_index_space=False
) -> tuple[sitk.Image, sitk.Image]:
    """Orient to RAS, then use linear CT and nearest-neighbour mask sampling.

    Trust each input's physical geometry. Override the mask header only for
    verified index-space annotations from this CT with identical voxel ordering.
    """
    if mask_in_ct_index_space:
        if ct.GetSize() != mask.GetSize():
            raise ValueError("An index-space mask must have the same dimensions as its CT")
        mask = sitk.Image(mask)
        mask.CopyInformation(ct)
    ct = sitk.DICOMOrient(ct, "RAS")
    mask = sitk.DICOMOrient(mask, "RAS")
    new_size = [
        int(round(size * spacing / target))
        for size, spacing, target in zip(ct.GetSize(), ct.GetSpacing(), WORK_SPACING)
    ]
    # DICOMOrient permutes/flips axes but does not remove acquisition obliquity.
    ras_direction = np.diag([-1., -1., 1.])
    origin = ct.GetOrigin()
    if not np.allclose(np.reshape(ct.GetDirection(), (3, 3)), ras_direction, atol=1e-7, rtol=0):
        # Enclose the physical voxel edges (not just centres) on an axis-aligned RAS grid.
        bounds = [(-0.5, n - 0.5) for n in ct.GetSize()]
        corners = np.array([ct.TransformContinuousIndexToPhysicalPoint(p) for p in product(*bounds)])
        corners = corners @ ras_direction
        spacing = np.array(WORK_SPACING)
        new_size = np.ceil(np.ptp(corners, axis=0) / spacing).astype(int).tolist()
        origin = tuple(ras_direction @ (corners.min(axis=0) + spacing / 2))
    resampler = sitk.ResampleImageFilter()
    resampler.SetSize(new_size)
    resampler.SetOutputSpacing(WORK_SPACING)
    resampler.SetOutputOrigin(origin)
    resampler.SetOutputDirection(ras_direction.ravel().tolist())
    resampler.SetInterpolator(sitk.sitkLinear)
    resampler.SetDefaultPixelValue(WORK_HU[0])
    ct_iso = resampler.Execute(ct)

    resampler.SetReferenceImage(ct_iso)
    resampler.SetInterpolator(sitk.sitkNearestNeighbor)
    resampler.SetDefaultPixelValue(0)
    mask_iso = resampler.Execute(mask)
    ct_iso = sitk.Clamp(ct_iso, sitk.sitkInt16, WORK_HU[0], WORK_HU[1])
    return ct_iso, mask_iso


def crop_or_pad_pair(
    ct: sitk.Image, mask: sitk.Image, target_size: tuple[int, int, int] = WORK_SIZE,
    *, empty_post_center_z=None
) -> tuple[sitk.Image, sitk.Image]:
    """Apply identical crop/pad extents and reset both output origins to zero.

    The z centre is the mean z coordinate of lesion voxels. Crop windows are
    clamped to available data; padding is added only at the upper-index end.
    """
    mask_array = sitk.GetArrayViewFromImage(mask)  # z, y, x
    z_indices = np.where(mask_array > 0.5)[0]
    if z_indices.size:
        centre_z = int(np.round(np.mean(z_indices)))
    elif empty_post_center_z is not None and 0 <= empty_post_center_z < ct.GetSize()[2]:
        centre_z = empty_post_center_z
    else:
        raise ValueError("Empty mask: for confirmed empty follow-up only, supply a valid --empty-post-center-z")
    sx, sy, sz = ct.GetSize()
    tx, ty, tz = target_size
    start = [
        max(0, (sx - tx) // 2) if sx >= tx else 0,
        max(0, (sy - ty) // 2) if sy >= ty else 0,
        max(0, min(centre_z - tz // 2, sz - tz)) if sz >= tz else 0,
    ]
    crop_size = [min(tx, sx), min(ty, sy), min(tz, sz)]
    pad_upper = [target - size for target, size in zip(target_size, crop_size)]

    def apply(image: sitk.Image, padding_value: float) -> sitk.Image:
        cropped = sitk.RegionOfInterest(image, crop_size, start)
        output = sitk.ConstantPad(cropped, [0, 0, 0], pad_upper, padding_value)
        output.SetOrigin((0.0, 0.0, 0.0))
        return output

    return apply(ct, WORK_HU[0]), apply(mask, 0)


def prepare_working_pair(
    ct_path: str | Path,
    mask_path: str | Path,
    output_ct: str | Path,
    output_mask: str | Path,
    *, mask_in_ct_index_space=False, empty_post_center_z=None,
) -> None:
    ct = read_image_robust(ct_path)
    mask = read_image_robust(mask_path)
    initially_empty = not np.any(sitk.GetArrayViewFromImage(mask) > 0.5)
    if empty_post_center_z is not None and not initially_empty:
        raise ValueError("--empty-post-center-z is only valid for an empty source follow-up mask")
    ct, mask = resample_pair_to_isotropic(ct, mask, mask_in_ct_index_space=mask_in_ct_index_space)
    ct, mask = crop_or_pad_pair(ct, mask, empty_post_center_z=empty_post_center_z)
    if not initially_empty and not np.any(sitk.GetArrayViewFromImage(mask) > 0.5):
        raise ValueError("Cropping removed the entire source lesion; check the input geometry and crop")
    write_image_robust(ct, output_ct)
    write_image_robust(mask, output_mask)


def to_wsl_path(path: str | Path) -> str:
    value = str(Path(path).resolve())
    drive = value[0].lower()
    rest = value[2:].lstrip("\\/").replace("\\", "/")
    return f"/mnt/{drive}/{rest}"


def run(command: list[str]) -> None:
    subprocess.run(command, check=True)


def ensure_exec_permission(deeds_dir: Path) -> None:
    """Set execute permissions for the DEEDS programs in WSL."""
    run([
        "wsl", "chmod", "+x",
        to_wsl_path(deeds_dir / "linearBCV"),
        to_wsl_path(deeds_dir / "deedsBCV"),
    ])


def generate_qa(ct_path: Path, mask_path: Path, output_png: Path, title: str) -> None:
    """Read ASCII-staged images and display the slice with the largest lesion area."""
    ct = sitk.GetArrayFromImage(sitk.ReadImage(str(ct_path)))
    mask = sitk.GetArrayFromImage(sitk.ReadImage(str(mask_path)))
    areas = np.sum(mask > 0, axis=(1, 2))
    z = int(np.argmax(areas)) if np.max(areas) > 0 else ct.shape[0] // 2

    # Flip both arrays for display without changing the saved image orientation.
    ct_slice = np.flipud(np.clip(ct[z], *QA_CLIP_RANGE))
    mask_slice = np.flipud(mask[z])
    overlay = np.zeros((*mask_slice.shape, 4))
    overlay[mask_slice > 0] = [1, 0, 0, 0.4]
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(ct_slice, cmap="gray")
    ax.imshow(overlay)
    ax.set_title(f"{title} (Slice {z})", fontsize=10)
    ax.axis("off")
    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_png, bbox_inches="tight", dpi=120)
    plt.close(fig)


def copy_reference_and_generate_qa(
    reference_ct: Path, reference_mask: Path, output_dir: Path
) -> tuple[Path, Path]:
    """Copy the prepared reference pair and generate its QA image."""
    output_dir.mkdir(parents=True, exist_ok=True)
    out_ct = output_dir / "pre_arterial_ct.nii.gz"
    out_mask = output_dir / "pre_arterial_mask.nii.gz"
    with ascii_temporary_directory() as temporary:
        work = Path(temporary)
        ct_work, mask_work = work / "reference_ct.nii.gz", work / "reference_mask.nii.gz"
        shutil.copy2(reference_ct, ct_work)
        shutil.copy2(reference_mask, mask_work)
        generate_qa(ct_work, mask_work, output_dir / "pre_arterial_QA.png", "pre_arterial")
        shutil.copy2(ct_work, out_ct)
        shutil.copy2(mask_work, out_mask)
    return out_ct, out_mask


def register_one(
    fixed_ct: Path,
    moving_ct: Path,
    moving_mask: Path,
    deeds_dir: Path,
    output_dir: Path,
    label: str,
) -> None:
    """Register a prepared CT/mask pair with affine and deformable DEEDS stages."""
    moved_ct = output_dir / f"{label}_ct.nii.gz"
    moved_mask = output_dir / f"{label}_mask.nii.gz"
    affine_matrix = output_dir / f"{label}_affine_matrix.txt"
    if any(path.exists() for path in (moved_ct, moved_mask, affine_matrix)):
        raise FileExistsError("Registration outputs already exist; use a fresh patient directory")

    output_dir.mkdir(parents=True, exist_ok=True)
    with ascii_temporary_directory() as temporary:
        work = Path(temporary)
        fixed_raw = work / "fixed_raw.nii.gz"
        moving_raw = work / "moving_raw.nii.gz"
        mask_raw = work / "mask_raw.nii.gz"
        # Stage files before reading to support non-ASCII source paths.
        shutil.copy2(fixed_ct, fixed_raw)
        shutil.copy2(moving_ct, moving_raw)
        shutil.copy2(moving_mask, mask_raw)
        fixed_work = work / "fixed.nii.gz"
        moving_work = work / "moving.nii.gz"
        mask_work = work / "moving_mask.nii.gz"

        sitk.WriteImage(sitk.Cast(sitk.ReadImage(str(fixed_raw)), sitk.sitkFloat32), str(fixed_work))
        sitk.WriteImage(sitk.Cast(sitk.ReadImage(str(moving_raw)), sitk.sitkFloat32), str(moving_work))
        sitk.WriteImage(sitk.Cast(sitk.ReadImage(str(mask_raw)), sitk.sitkInt16), str(mask_work))

        output_prefix = work / "registered"
        linear = to_wsl_path(deeds_dir / "linearBCV")
        nonlinear = to_wsl_path(deeds_dir / "deedsBCV")
        ensure_exec_permission(deeds_dir)

        run([
            "wsl", linear,
            "-F", to_wsl_path(fixed_work),
            "-M", to_wsl_path(moving_work),
            "-O", to_wsl_path(output_prefix),
        ])
        run([
            "wsl", nonlinear,
            "-F", to_wsl_path(fixed_work),
            "-M", to_wsl_path(moving_work),
            "-A", to_wsl_path(Path(f"{output_prefix}_matrix.txt")),
            "-S", to_wsl_path(mask_work),
            "-L", LEVEL_SCHEDULE,
            "-O", to_wsl_path(output_prefix),
        ])

        generate_qa(
            Path(f"{output_prefix}_deformed.nii.gz"),
            Path(f"{output_prefix}_deformed_seg.nii.gz"),
            output_dir / f"{label}_QA.png",
            label,
        )
        shutil.copy2(Path(f"{output_prefix}_deformed.nii.gz"), moved_ct)
        shutil.copy2(Path(f"{output_prefix}_deformed_seg.nii.gz"), moved_mask)
        shutil.copy2(Path(f"{output_prefix}_matrix.txt"), affine_matrix)


def full_field_reference(image: sitk.Image) -> sitk.Image:
    """Preserve the physical centre and full voxel field of view when resizing."""
    size = np.asarray(image.GetSize(), dtype=float)
    spacing = np.asarray(image.GetSpacing(), dtype=float)
    output_size = np.asarray(FINAL_SIZE, dtype=float)
    output_spacing = spacing * size / output_size
    direction = np.asarray(image.GetDirection()).reshape(3, 3)
    centre = np.asarray(image.GetOrigin()) + direction @ ((size - 1) * spacing / 2)
    origin = centre - direction @ ((output_size - 1) * output_spacing / 2)
    reference = sitk.Image(FINAL_SIZE, sitk.sitkFloat32)
    reference.SetSpacing(tuple(float(value) for value in output_spacing))
    reference.SetOrigin(tuple(float(value) for value in origin))
    reference.SetDirection(image.GetDirection())
    return reference


def finalize_registered_pair(
    ct_path: str | Path,
    mask_path: str | Path,
    output_ct: str | Path,
    output_mask: str | Path,
    *, allow_empty_post_mask=False,
) -> None:
    """Resize the full image, clip HU, and save int16 CT and binary uint8 masks."""
    ct = read_image_robust(ct_path)
    mask = read_image_robust(mask_path)
    if not same_geometry(ct, mask):
        raise ValueError("Input CT and mask geometry do not match.")
    initially_empty = not np.any(sitk.GetArrayViewFromImage(mask) > 0)
    reference = full_field_reference(ct)
    ct = sitk.Resample(
        sitk.Cast(ct, sitk.sitkFloat32), reference,
        sitk.Transform(3, sitk.sitkIdentity), sitk.sitkLinear,
        float(MODEL_HU[0]), sitk.sitkFloat32,
    )
    ct = sitk.Clamp(ct, sitk.sitkFloat32, MODEL_HU[0], MODEL_HU[1])
    ct = sitk.Cast(sitk.Round(ct), sitk.sitkInt16)
    mask = sitk.Resample(
        sitk.Cast(mask > 0, sitk.sitkUInt8), reference,
        sitk.Transform(3, sitk.sitkIdentity), sitk.sitkNearestNeighbor,
        0, sitk.sitkUInt8,
    )
    mask = sitk.Cast(mask > 0, sitk.sitkUInt8)
    if not np.any(sitk.GetArrayViewFromImage(mask)) and not (allow_empty_post_mask and initially_empty):
        raise ValueError("The resized mask is empty.")
    write_image_robust(ct, output_ct)
    write_image_robust(mask, output_mask)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    prepare = stages.add_parser("prepare", help="Resample, orient, and crop/pad a CT/mask pair")
    registration = stages.add_parser(
        "register",
        help="Register prepared phase pairs to pretreatment arterial CT",
        description="Inputs must be CT/mask NIfTI pairs produced by the prepare stage.",
    )
    finalize = stages.add_parser("finalize", help="Resize a registered pair and clip CT HU")
    for stage in (prepare, finalize):
        stage.add_argument("ct", help="CT image file or single-series DICOM directory")
        stage.add_argument("mask")
        stage.add_argument("output_ct")
        stage.add_argument("output_mask")
    prepare.add_argument("--mask-in-ct-index-space", action="store_true",
                         help="Override mask geometry only for verified voxel-index annotations from this CT")
    prepare.add_argument("--empty-post-center-z", type=int,
                         help="Reviewed zero-based slice on the 1-mm RAS grid for a confirmed empty follow-up")
    finalize.add_argument("--allow-empty-post-mask", action="store_true",
                          help="Allow a confirmed empty follow-up mask; never accept loss of a nonempty lesion")
    for phase in ("pre-arterial", "pre-portal", "post-arterial", "post-portal"):
        registration.add_argument(f"--{phase}-ct", type=Path, required=phase.startswith("pre-"))
        registration.add_argument(f"--{phase}-mask", type=Path, required=phase.startswith("pre-"))
    registration.add_argument("--deeds-dir", type=Path, required=True)
    registration.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.stage in ("prepare", "finalize"):
        function = prepare_working_pair if args.stage == "prepare" else finalize_registered_pair
        opts = (dict(mask_in_ct_index_space=args.mask_in_ct_index_space, empty_post_center_z=args.empty_post_center_z)
                if args.stage == "prepare" else dict(allow_empty_post_mask=args.allow_empty_post_mask))
        function(args.ct, args.mask, args.output_ct, args.output_mask, **opts)
        return

    post = (args.post_arterial_ct, args.post_arterial_mask, args.post_portal_ct, args.post_portal_mask)
    if any(post) and not all(post):
        parser.error("Supply both follow-up CT/mask pairs or omit all follow-up inputs")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error("Use a new or empty registration directory for each patient")
    reference_ct, _ = copy_reference_and_generate_qa(
        args.pre_arterial_ct, args.pre_arterial_mask, args.output_dir
    )
    registrations = (
        (args.pre_portal_ct, args.pre_portal_mask, "pre_portal"),
        (args.post_arterial_ct, args.post_arterial_mask, "post_arterial"),
        (args.post_portal_ct, args.post_portal_mask, "post_portal"),
    )
    for moving_ct, moving_mask, label in registrations:
        if moving_ct is None:
            continue
        register_one(
            reference_ct, moving_ct, moving_mask,
            args.deeds_dir, args.output_dir, label,
        )


if __name__ == "__main__":
    main()
