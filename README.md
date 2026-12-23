# Breast ultrasound lesion segmentation for a robotic ultrasound simulation

Lesion segmentation in breast ultrasound with **nnU-Net v2** and **UNet++ (ResNet34)**, trained on **BUS-BRA** and tested on **BrEaST**, with a focus on accuracy and latency (one image at a time) for use in a robotic ultrasound simulation.

Status (December 2026): baseline verification and timing measurements are finished; the simulation and update-rate study have not started. The full discussion, with limitations and open questions, is in the reports in `docs/` (English and Turkish). The tables below are a short extract.

## Repository layout

```
README.md
.gitignore
docs/               reports (EN / TR) and the results workbook
nnunet/v2/          nnU-Net scripts: patient-wise splits, training, evaluation, timing, figures, commands_v2.md
unetpp_fixed/       UNet++ scripts: corrected loss (single sigmoid), sorted patient order, seeds, evaluation, timing
results/            small result files only (CSV, JSON, figures, environment records)
```

The first version of the project (the original nnU-Net and UNet++ scripts, kept unchanged) lives in the separate repository `breast-us-lesion-segmentation`.

Not in the repository (see `.gitignore`): datasets, nnU-Net `raw/preprocessed/results` folders, checkpoints (`*.pth`), predictions (`*.nii.gz`), arrays (`*.npy`), virtual environments.

## Data

- **BUS-BRA**: 1875 images, 1064 patients (training and validation). File names `bus_<id>-<suffix>.png`: suffix `l` / `r` = left / right breast image, `s` = patient with a single image. The patient ID is the numeric part; all images of a patient are kept in the same fold. Known data issue: `bus_0091_l` shows the on-image text “MAMA DIREITA” (right breast) although the suffix says left; our code does not use the suffix.
- **BrEaST**: 256 images, 252 with lesion masks (lesion-free: case045, case061, case209, case213). It is an **external dataset that was used during development** (it informed preprocessing choices); a final independent assessment needs additional held-out data.
- nnU-Net input: grayscale PNG, min-max to 0–255, bilinear resize to 320 × 320 (masks nearest), NIfTI (H, W, 1). UNet++ input: 256 × 256.

## Environments

| | nnU-Net | UNet++ |
|---|---|---|
| Python | 3.12.3 | see `results/environment/` |
| Main packages | nnunetv2 2.8.1, torch 2.12.1+cu130, nibabel 5.4.2, numpy 2.5.0, opencv-python 4.13.0.92, SimpleITK 2.5.5 | torch 2.12.1+cu130, segmentation-models-pytorch 0.6.0, opencv-python 5.1.0.95, scikit-learn 1.10.0, matplotlib 3.11.2 |
| Hardware | 2 × NVIDIA RTX PRO 6000 Blackwell (shared workstation), driver 580.173.02; all runs on GPU 1 | same |

Complete `pip freeze` files are in `results/environment/`; use them to reproduce the environments.

## Reproducing the runs

nnU-Net (workstation; variables `nnUNet_raw`, `nnUNet_preprocessed`, `nnUNet_results` must be set; commands as used in `nnunet/v2/commands_v2.md`):

```bash
python nnunet/v2/make_patientwise_splits.py --labels_dir $nnUNet_raw/Dataset004_BUSBRA_resized_pw/labelsTr \
    --out_file $nnUNet_preprocessed/Dataset004_BUSBRA_resized_pw/splits_final.json
python nnunet/v2/train_v2.py --dataset_id 4
nnUNetv2_predict -d Dataset004_BUSBRA_resized_pw -i <imagesTs> -o <out> -f 0 1 2 3 4 -tr nnUNetTrainer -c 2d -p nnUNetPlans   # add --disable_tta for no mirroring; -f 2 for the single model
python nnunet/v2/evaluate_v2.py --gt_dir <labelsTs> --pred_dir <out> --out_dir <eval>
python nnunet/v2/inference_time_v3.py --help      # stage-wise latency (Dataset003, fold 0); inference_time_v3_ds4.py is the copy with fold 2
```

UNet++ (run from the repository root; the scripts import `common.py` from their own folder):

```bash
python unetpp_fixed/train_seeded.py --busbra_dir "<BUS-BRA root with Images/ and Masks/>" --out_dir <out> --seed 42
python unetpp_fixed/evaluate.py --breast_dir "<BrEaST root with Images/ and Masks/>" --checkpoint <out>/best_model_fold<N>.pth --out_dir <out>/breast_eval
python unetpp_fixed/evaluate_modes.py --breast_dir "<BrEaST root with Images/ and Masks/>" --checkpoint <out>/best_model_fold<N>.pth --out_dir <out>/breast_eval_modes   # single pass and TTA + post-processing
python unetpp_fixed/inference_time_v2.py --images_dir "<BrEaST Images>" --checkpoint <out>/best_model_fold<N>.pth --out_dir <out>/timing_full --n_warmup 10 --repeats 3
```

`unetpp_fixed/train.py` is the corrected but unseeded version (used for the second UNet++ run); `train_seeded.py` is the final one. The scripts in `nnunet/v2` and `unetpp_fixed` were run on the workstation as described in the reports; there are no automated tests.

## Main results

Latency in ms, median / p95, workstation GPU 1, one image at a time, model loaded, 10 warm-up images, 256 images × 3 repeats (768 measurements, not independent samples). End-to-end = decoded grayscale array → final mask at original size.

**nnU-Net (Dataset004, patient-wise split)**

| Configuration | BUS-BRA val. Dice / IoU (fold 2) | BrEaST Dice / IoU | Network only | End-to-end |
|---|---|---|---|---|
| Ensemble (5 folds) + mirroring | not assessable† | 77.26 / 67.98 | 166.3 / 166.9 | 168.4 / 169.1 |
| Ensemble (5 folds), no mirroring | not assessable† | 76.64 / 67.20 | 143.7 / 144.3 | 145.8 / 146.6 |
| Single model (fold 2) + mirroring | 91.40 / 84.87 | 77.32 / 67.67 | 33.8 / 33.9 | 35.9 / 36.2 |
| Single model (fold 2), no mirroring | 90.72 / 83.79 | 75.73 / 65.97 | 29.0 / 29.2 | 31.0 / 31.4 |

† Every BUS-BRA validation image was in the training data of four of the five ensemble members. The single model was chosen on BUS-BRA validation (highest fold Dice); the fold differences are about one Dice point, so the choice is weak.

**UNet++ (corrected loss, seeded, final run)**

| Configuration | BUS-BRA val. Dice (5-fold mean ± std)‡ | BrEaST Dice / IoU (fold 4) | Network only | End-to-end |
|---|---|---|---|---|
| Single forward pass (no TTA, no post-processing) | 89.78 ± 0.83 | 74.76 / 65.71 | 2.1 / 2.2 | 2.3 / 2.4 |
| TTA (4 passes) + post-processing | not evaluated | 75.97 / 67.01 | 8.4 / 8.4 | 8.6 / 8.7 |

‡ Validation Dice of the epoch selected on the same validation set (slightly optimistic), computed during training with a single forward pass. On BrEaST, TTA + post-processing is about 1.2 Dice points higher than the single pass at about 3.7 times the end-to-end time; this is one checkpoint and one training run. The two tables use different evaluation protocols (resolution, mask construction, TTA) and are **not directly comparable**.

## Findings worth knowing

- **Patient leakage (nnU-Net):** with the default random split, images of 635 of 1064 patients fell into different validation folds. Retraining on a patient-wise split gave a 5-fold validation Dice of 90.81 (91.14 with the leaky split).
- **Baseline check:** the Dataset003 checkpoints reproduced the reported BrEaST result (Dice 76.76); in 51 of 252 images the mask differs by at most 9 pixels (cause not verified).
- **UNet++ double sigmoid:** the model ended with a sigmoid and the smp Dice/Focal loss applies one itself (a perfect prediction passed as probabilities gives a Dice loss of 0.3447, as logits 0.0). Corrected and retrained. Three runs (87.40 → 89.60 → 89.78 validation Dice) differ in more than the sigmoid, so the gain cannot be attributed to the fix alone.
- **Failures on BrEaST:** 29 of 252 images have Dice < 0.5 in all four nnU-Net configurations and also with the earlier Dataset003 ensemble; in the five inspected cases the prediction lies on a different dark structure than the reference. On BUS-BRA the five worst images show partial overlap (mostly under-segmentation of large lesions with unclear borders). Figures in `results/figures/`.
- **Lesion-free BrEaST images:** nnU-Net predicted a lesion on 4 of 4 in every configuration.
- **Latency depends on GPU load:** with another user’s job on GPU 0, the same code was about nine times slower (dry run, not used in the tables).

## Limitations

Single training runs (UNet++ runs differ by about 3 Dice points on BrEaST); BrEaST influenced development; the ensemble cannot be assessed on BUS-BRA validation without leakage; the single-model choice is weak; latencies are for this workstation and GPU; UNet++ seeds do not guarantee identical numbers on other hardware or library versions.

## Next steps

Choose a configuration and test it in the robotic simulation; study how far the segmentation update rate can be reduced, especially during probe movement.
