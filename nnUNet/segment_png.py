"""segment_png.py  Segment lesions in ultrasound PNG images with the trained nnU-Net, in memory (model loaded once).

Preprocessing reproduces the training pipeline: grayscale -> min-max to 0-255 -> bilinear resize to 320x320.
Training NIfTI files stored images as (H, W, 1), so nnU-Net saw every image transposed.
This module reproduces that orientation (to_nnunet_array / from_nnunet_mask).

Usage (selfcheck against saved predictions, BrEaST PNGs):
    python segment_png.py --model_folder <.../nnUNetTrainer__nnUNetPlans__2d> --input_dir <BrEaST Images> \
        --output_dir <out> --selfcheck_ref_dir <nnUNet_predictions_v3> --max_images 30
"""
import os
import csv
import argparse
import cv2
import numpy as np
import torch
import nibabel as nib
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

TARGET = 320


def min_max_resize(gray):
    img = gray.astype(np.float32)
    img = (img - img.min()) / (img.max() - img.min() + 1e-8)
    img = (img * 255).astype(np.uint8)
    return cv2.resize(img.astype(np.float32), (TARGET, TARGET), interpolation=cv2.INTER_LINEAR)


def to_nnunet_array(resized):
    # NIfTI (H, W, 1) is read by nnU-Net as (channel, z, y, x) = (1, 1, W, H)
    return np.ascontiguousarray(resized.T[None, None]).astype(np.float32)


def from_nnunet_mask(seg):
    # nnU-Net returns (z, y, x) = (1, W, H) -> back to (H, W)
    return np.ascontiguousarray(seg[0].T).astype(np.uint8)


class LesionSegmenter:
    def __init__(self, model_folder, folds=(0, 1, 2, 3, 4), checkpoint="checkpoint_final.pth",
                 use_mirroring=True, device=None):
        device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.predictor = nnUNetPredictor(
            tile_step_size=0.5, use_gaussian=True, use_mirroring=use_mirroring,
            perform_everything_on_device=(device.type == "cuda"), device=device,
            verbose=False, verbose_preprocessing=False, allow_tqdm=False)
        self.predictor.initialize_from_trained_model_folder(model_folder, use_folds=folds, checkpoint_name=checkpoint)

    def segment(self, gray):
        """gray: 2D uint8 array (H, W). Returns the mask at original size (0/1) and simple lesion statistics."""
        h, w = gray.shape
        seg = self.predictor.predict_single_npy_array(
            to_nnunet_array(min_max_resize(gray)), {"spacing": [1.0, 1.0, 1.0]}, None, None, False)
        mask_320 = from_nnunet_mask(seg)
        mask = cv2.resize(mask_320, (w, h), interpolation=cv2.INTER_NEAREST)
        area = int(mask_320.sum())
        return {"mask": mask, "mask_320": mask_320, "area_px_320": area, "area_fraction": area / mask_320.size}


def dice(a, b):
    s = a.sum() + b.sum()
    return 1.0 if s == 0 else 2.0 * (a & b).sum() / s


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_folder", required=True)
    p.add_argument("--input_dir", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--max_images", type=int, default=0, help="0 = all")
    p.add_argument("--selfcheck_ref_dir", default=None,
                   help="folder with reference predictions breast_<name>.nii.gz (320x320) for the selfcheck")
    args = p.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    segmenter = LesionSegmenter(args.model_folder, tuple(args.folds))
    names = sorted(f for f in os.listdir(args.input_dir) if f.lower().endswith(".png"))
    if args.max_images:
        names = names[:args.max_images]

    rows, agreement = [], []
    for name in names:
        stem = os.path.splitext(name)[0]
        gray = cv2.imread(os.path.join(args.input_dir, name), cv2.IMREAD_GRAYSCALE)
        res = segmenter.segment(gray)
        cv2.imwrite(os.path.join(args.output_dir, f"{stem}_mask.png"), res["mask"] * 255)
        rows.append([name, res["area_px_320"], f"{res['area_fraction']:.5f}"])
        if args.selfcheck_ref_dir:
            ref_path = os.path.join(args.selfcheck_ref_dir, f"breast_{stem}.nii.gz")
            if os.path.exists(ref_path):
                ref = (nib.load(ref_path).get_fdata().squeeze() > 0).astype(np.uint8)
                agreement.append(dice(res["mask_320"], ref))

    with open(os.path.join(args.output_dir, "lesion_areas.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "area_px_320", "area_fraction"])
        w.writerows(rows)

    print(f"Segmented {len(names)} images -> {args.output_dir}")
    if agreement:
        print(f"SELFCHECK vs saved predictions: mean Dice agreement {np.mean(agreement):.4f}, "
              f"min {np.min(agreement):.4f} (n={len(agreement)})")
        print("Expected: close to 1.0. If it is much lower, the image orientation or preprocessing differs.")


if __name__ == "__main__":
    main()