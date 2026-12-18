"""show_failures.py  Side-by-side view of failure cases: ultrasound | ground truth (green) | prediction (red).

Read-only: does not change any existing file. Preprocessing of the PNG is copied from segment_png.py
(min-max to 0-255, bilinear resize to 320x320) so the image is aligned with the 320x320 NIfTI masks.

Usage:
    python show_failures.py --png_dir <BrEaST Images> --gt_dir <labelsTs> --pred_dir <predictions> \
        --out_dir <folder> --cases case033 case130 case136 case167 case001
"""
import os
import argparse
import cv2
import numpy as np
import nibabel as nib

TARGET = 320
SCALE = 2


def min_max_resize(gray):
    img = gray.astype(np.float32)
    img = (img - img.min()) / (img.max() - img.min() + 1e-8)
    img = (img * 255).astype(np.uint8)
    return cv2.resize(img.astype(np.float32), (TARGET, TARGET), interpolation=cv2.INTER_LINEAR)


def load_mask(path):
    return (nib.load(path).get_fdata().squeeze() > 0).astype(np.uint8)


def draw(base_bgr, mask, color):
    out = base_bgr.copy()
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(out, contours, -1, color, 2)
    return out


def label(img, text):
    cv2.putText(img, text, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    return img


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--png_dir", required=True)
    p.add_argument("--gt_dir", required=True)
    p.add_argument("--pred_dir", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--cases", nargs="+", required=True, help="e.g. case033 case130")
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    for case in args.cases:
        gt_path = os.path.join(args.gt_dir, f"breast_{case}.nii.gz")
        pred_path = os.path.join(args.pred_dir, f"breast_{case}.nii.gz")
        gray = cv2.imread(os.path.join(args.png_dir, f"{case}.png"), cv2.IMREAD_GRAYSCALE)
        if gray is None or not os.path.exists(gt_path) or not os.path.exists(pred_path):
            print(f"{case}: PNG, GT or prediction not found, skipped")
            continue
        gt = load_mask(gt_path)
        pred = load_mask(pred_path)
        base = cv2.cvtColor(np.clip(min_max_resize(gray), 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
        dice = 2.0 * (gt & pred).sum() / max(1, gt.sum() + pred.sum())
        panels = [label(base.copy(), f"{case} image"),
                  label(draw(base, gt, (0, 255, 0)), f"GT {int(gt.sum())} px"),
                  label(draw(base, pred, (0, 0, 255)), f"pred {int(pred.sum())} px  dice {dice:.3f}")]
        row = cv2.hconcat(panels)
        row = cv2.resize(row, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_NEAREST)
        out_path = os.path.join(args.out_dir, f"{case}.png")
        cv2.imwrite(out_path, row)
        print(f"{case}: GT {int(gt.sum())} px, pred {int(pred.sum())} px, dice {dice:.3f} -> {out_path}")


if __name__ == "__main__":
    main()