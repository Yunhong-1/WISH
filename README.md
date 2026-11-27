# WISH

WISH simulates post-treatment arterial- and portal venous-phase CT under two regimens: TACE alone and TACE combined with immune checkpoint inhibitors and antiangiogenic agents. Two regimen-specific survival models combine the simulated CT, pretreatment CT and baseline clinical variables to compare 36-month restricted mean survival time (RMST). This is research software, not a clinical decision tool.

## Setup

Run the scripts from the repository root using Python 3.10 or later. For the full pipeline, install CUDA-compatible PyTorch and torchvision first, then install the project dependencies:

```bash
python -m pip install setuptools wheel ninja packaging
python -m pip install --no-build-isolation -r requirements.txt
```

Generation requires Wan2.1-VACE-1.3B, the DINOv3 ViT-H/16+ weights and a local DINOv3 source checkout (`WISH_DINO_REPO`). Inference also requires a trained WISH generator and, for survival prediction, both survival checkpoints (`TACE.pt` and `TACE_ICI.pt`). Weights and patient data are not included. The released paired loss and sampling defaults have not been used to reproduce the original numerical results.

## Inputs and privacy

**All patient data must be de-identified and reviewed before use.** Use study codes rather than hospital identifiers. Check filenames, free text, image pixels and metadata. The optional [text extraction script](preprocessing/text_preprocessing.py) sends the original record contents to the configured external service; it does not anonymize them. Use only an approved endpoint, review the extracted text and keep patient-level inputs and outputs outside the repository.

Supply one CSV row per patient. Image paths may be relative to the CSV. The generator expects registered CT in HU and binary lesion masks on the same grid: 256 x 256 x 144 voxels, spaced 1.25 x 1.25 x 1 mm. A denotes arterial and V portal venous. For raw scans, the [image preprocessing script](preprocessing/image_preprocessing.py) provides `prepare`, `register` and `finalize`; registration uses DEEDS through Windows/WSL.

| Task | CSV fields |
| --- | --- |
| Simulate both regimens | `patient_id`, `pre_A`, `pre_V`, `mask_A`, `mask_V`, `treatment_template`. Include one literal `{regimen}` in the reviewed pretreatment text. |
| Train the generator | Also supply `split=train`, `received` (`TACE` or `TACE_ICI`) and matched `post_A`, `post_V`. |
| Compare predicted survival | Add the 27 [baseline clinical variables](survival/dataset.py). Paired prediction does not need the actual regimen or observed follow-up. Survival fitting also requires the received regimen, `os_months`, `event` and distinct training and internal-validation patients. |

## Example

The first command requires only NumPy and nibabel. It creates a synthetic pretreatment case, two masks and a manifest; it does not produce model predictions. The next commands require the weights above. Replace the uppercase paths with local locations.

```bash
python examples/make_demo.py demo_inputs
python generation/test.py --manifest demo_inputs/patient.csv --ckpt-dir WAN --dino-path DINO_WEIGHTS --weights WISH_WEIGHTS --output demo_inputs/virtual
python survival/train_generated_post_survival.py predict --manifest demo_inputs/patient.csv --generated demo_inputs/virtual --models SURVIVAL_MODELS --output demo_inputs/comparison.json
```

This produces four virtual CT volumes (two regimens by two phases), then a JSON comparison containing survival curves and RMST estimates. For training, see `python generation/train.py --help` and `python survival/train_generated_post_survival.py fit --help`. The `survival/` directory also contains the pretreatment-only and observed-follow-up comparators.

## CT evaluation

Score only the generated CT for the **received** regimen against its matched follow-up; there is no observed counterfactual reference. Use a cohort CSV with observed follow-up CT and lesion masks, or the [per-volume manifest format](ct_evaluation/example_manifest.csv) for external predictions.

```bash
python ct_evaluation/evaluate.py score --manifest cohort.csv --wish-run 2026 virtual/run2026 --cohort external --output scores
python ct_evaluation/evaluate.py summarize --input scores --output summary
```

Repeat `--wish-run SEED DIRECTORY` in the scoring command for each seed. SD is computed across five seed-level estimates only when the contributing patients and phases match for that metric; WISH additionally verifies input fingerprints and generation settings. See `seed_mismatches.csv` for exclusions.

CT segmentation uses TD-SAM with a Fact-TT adapter and custom CUDA operators. Build the extension with `python setup.py build_ext --inplace` from `ct_evaluation/tdsam/cuda/`, then supply the ViT-B and adapter checkpoints to `score --sam`. The bundled Segment Anything code retains its [upstream license](ct_evaluation/tdsam/segment_anything/LICENSE).
