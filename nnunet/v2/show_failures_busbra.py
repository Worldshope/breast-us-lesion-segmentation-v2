"""show_failures_busbra.py  Ultrasound | ground truth (green) | prediction (red) for BUS-BRA validation cases.

Read-only. Uses the resized 320x320 NIfTI files of the nnU-Net dataset directly (image, label, prediction).

Usage (nnunet environment: needs nibabel and opencv):
    python show_failures_busbra.py --raw_dir $nnUNet_raw/Dataset004_BUSBRA_resized_pw \
        --pred_dir /data/users/dataset/fold2_val_pred_mirroring --out_dir /data/users/dataset/failure_views_busbra \
        --cases bus_0287_l bus_0868_r bus_0091_r bus_0091_l bus_0219_r
"""
import os
import argparse
import cv2
import numpy as np
import nibabel as nib

SCALE = 2


def load_array(path):
    return nib.load(path).get_fdata().squeeze()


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
    p.add_argument("--raw_dir", required=True, help="nnUNet_raw/<dataset> folder with imagesTr and labelsTr")
    p.add_argument("--pred_dir", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--cases", nargs="+", required=True, help="e.g. bus_0287_l")
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    for case in args.cases:
        img_path = os.path.join(args.raw_dir, "imagesTr", f"{case}_0000.nii.gz")
        gt_path = os.path.join(args.raw_dir, "labelsTr", f"{case}.nii.gz")
        pred_path = os.path.join(args.pred_dir, f"{case}.nii.gz")
        if not all(os.path.exists(x) for x in (img_path, gt_path, pred_path)):
            print(f"{case}: image, label or prediction not found, skipped")
            continue
        img = load_array(img_path)
        gt = (load_array(gt_path) > 0).astype(np.uint8)
        pred = (load_array(pred_path) > 0).astype(np.uint8)
        base = cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
        dice = 2.0 * (gt & pred).sum() / max(1, gt.sum() + pred.sum())
        panels = [label(base.copy(), f"{case} image"),
                  label(draw(base, gt, (0, 255, 0)), f"GT {int(gt.sum())} px"),
                  label(draw(base, pred, (0, 0, 255)), f"pred {int(pred.sum())} px  dice {dice:.3f}")]
        row = cv2.resize(cv2.hconcat(panels), None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_NEAREST)
        out_path = os.path.join(args.out_dir, f"{case}.png")
        cv2.imwrite(out_path, row)
        print(f"{case}: GT {int(gt.sum())} px, pred {int(pred.sum())} px, dice {dice:.3f} -> {out_path}")


if __name__ == "__main__":
    main()