"""Write a synthetic, pretreatment-only WISH manifest and registered NIfTI inputs."""
import argparse
import csv
from pathlib import Path

import nibabel as nib
import numpy as np


def make_demo(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError("Use a new or empty demo directory")
    x, y, z = np.ogrid[:256, :256, :144]
    body = ((x-128)/93)**2 + ((y-128)/80)**2 + ((z-72)/62)**2 < 1
    lesion = ((x-104)/13)**2 + ((y-130)/11)**2 + ((z-70)/10)**2 < 1
    affine = np.diag([1.25, 1.25, 1., 1.])
    row = dict(patient_id="SYN001", treatment_template="Regimen: {regimen}.")
    for phase, intensity in (("A", 110), ("V", 78)):
        image = np.where(body, 52, -120).astype(np.int16)
        image[lesion] = intensity
        for key, data in (("pre", image), ("mask", lesion.astype(np.uint8))):
            field = f"{key}_{phase}"
            row[field] = field + ".nii.gz"
            volume = nib.Nifti1Image(data, affine)
            volume.header.set_xyzt_units("mm")
            nib.save(volume, out / row[field])
    row.update(age=60, tbil=17, sodium=140, alt=29, ast=32, ggt=45, alp=85, albumin=39,
               bun=5, creatinine=75, pt=12, inr=1.1, hs_crp=2, haemoglobin=135, platelets=170,
               nlr=2, monocytes=0.4, afp=24, cea=3, ca19_9=18, sex="female", ecog="0",
               aetiology="other", bclc="b", pvtt="absent", ascites="absent", child_pugh="a")
    with (out / "patient.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    make_demo(parser.parse_args().output)
