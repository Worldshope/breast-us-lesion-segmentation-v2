"""Per-image evaluation of nnU-Net predictions on the BrEaST external test set.

Metric definitions are identical to evaluate_new.py, so the mean values must reproduce the reported ones.
Extra outputs: per-image CSV, Dice distribution, and a check of the lesion-free images (no ground-truth mask).

Usage:
    python evaluate_v2.py --gt_dir <labelsTs> --pred_dir <predictions> --out_dir <results folder>
"""
import os
import sys
import csv
import json
import argparse
import numpy as np
import nibabel as nib


def calculate_metrics(y_true, y_pred):
    TP = np.sum((y_true == 1) & (y_pred == 1))
    FP = np.sum((y_true == 0) & (y_pred == 1))
    FN = np.sum((y_true == 1) & (y_pred == 0))
    TN = np.sum((y_true == 0) & (y_pred == 0))

    dice_denom = (2 * TP) + FP + FN
    dice = (2.0 * TP) / dice_denom if dice_denom > 0 else (1.0 if np.sum(y_true) == 0 and np.sum(y_pred) == 0 else 0.0)

    iou_denom = TP + FP + FN
    iou = TP / iou_denom if iou_denom > 0 else (1.0 if np.sum(y_true) == 0 and np.sum(y_pred) == 0 else 0.0)

    precision_denom = TP + FP
    precision = TP / precision_denom if precision_denom > 0 else 1.0   # 1.0 when nothing is predicted (as before)

    recall_denom = TP + FN
    recall = TP / recall_denom if recall_denom > 0 else 1.0

    specificity_denom = TN + FP
    specificity = TN / specificity_denom if specificity_denom > 0 else 1.0

    accuracy_denom = TP + TN + FP + FN
    accuracy = (TP + TN) / accuracy_denom if accuracy_denom > 0 else 1.0

    return dice, iou, precision, recall, specificity, accuracy


def load_binary(path):
    return (nib.load(path).get_fdata().astype(np.uint8) > 0).astype(np.uint8)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gt_dir", required=True)
    p.add_argument("--pred_dir", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    summary_path = os.path.join(args.out_dir, "summary.json")
    csv_path = os.path.join(args.out_dir, "per_image_metrics.csv")
    if os.path.exists(summary_path) and not args.overwrite:
        sys.exit(f"{summary_path} exists. Use another --out_dir or --overwrite.")

    names = ["dice", "iou", "precision", "recall", "specificity", "accuracy"]
    rows, lesion_free, skipped = [], [], []

    for f in sorted(x for x in os.listdir(args.pred_dir) if x.endswith(".nii.gz")):
        pred = load_binary(os.path.join(args.pred_dir, f))
        gt_path = os.path.join(args.gt_dir, f)
        if not os.path.exists(gt_path):            # image without any lesion mask
            lesion_free.append({"image": f, "pred_pixels": int(pred.sum())})
            continue
        gt = load_binary(gt_path)
        if pred.shape != gt.shape:
            skipped.append(f)
            continue
        vals = calculate_metrics(gt, pred)
        rows.append({"image": f, "gt_pixels": int(gt.sum()), "pred_pixels": int(pred.sum()),
                     **{n: float(v) for n, v in zip(names, vals)}})

    with open(csv_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["image", "gt_pixels", "pred_pixels"] + names)
        w.writeheader()
        w.writerows(rows)

    dice = np.array([r["dice"] for r in rows])
    nonempty = [r for r in rows if r["pred_pixels"] > 0]
    summary = {
        "n_images": len(rows),
        "mean_percent": {n: float(np.mean([r[n] for r in rows]) * 100) for n in names},
        "dice_distribution": {
            "std": float(dice.std()), "median": float(np.median(dice)),
            "p25": float(np.percentile(dice, 25)), "p75": float(np.percentile(dice, 75)),
            "min": float(dice.min()), "max": float(dice.max()),
            "n_dice_ge_0.8": int((dice >= 0.8).sum()), "n_dice_lt_0.5": int((dice < 0.5).sum()),
            "note": "population std (ddof=0)",
        },
        "n_empty_predictions_on_lesion_images": len(rows) - len(nonempty),
        "mean_precision_percent_nonempty_predictions": float(np.mean([r["precision"] for r in nonempty]) * 100) if nonempty else None,
        "lesion_free_images": {
            "n": len(lesion_free),
            "n_with_any_prediction": sum(1 for x in lesion_free if x["pred_pixels"] > 0),
            "details": lesion_free,
        },
        "skipped_shape_mismatch": skipped,
    }
    with open(summary_path, "w") as fh:
        json.dump(summary, fh, indent=2)

    print("=" * 60)
    print(f"Results ({len(rows)} images with lesion masks):")
    for n, label in zip(names, ["Dice Score (F1)", "IoU (Jaccard)", "Precision", "Recall (Sens.)", "Specificity", "Accuracy"]):
        print(f"{label:16s}: %{summary['mean_percent'][n]:.2f}")
    d = summary["dice_distribution"]
    print(f"Dice std {d['std']:.4f}, median {d['median']:.4f}, Dice>=0.8: {d['n_dice_ge_0.8']}, Dice<0.5: {d['n_dice_lt_0.5']}")
    print(f"Empty predictions on lesion images: {summary['n_empty_predictions_on_lesion_images']}")
    lf = summary["lesion_free_images"]
    print(f"Lesion-free images: {lf['n']}, with any predicted lesion: {lf['n_with_any_prediction']}")
    for x in lesion_free:
        print(f"   {x['image']}: {x['pred_pixels']} predicted pixels")
    print("=" * 60)
    print(f"Saved: {summary_path}, {csv_path}")


if __name__ == "__main__":
    main()