"""make_report_figures.py  Per-image Dice histograms and distribution statistics for the report.

Reads existing per-image CSV files only (no model, no GPU). Writes PNG figures and distribution_stats.txt.
Needs: numpy, matplotlib (both are in the UNet++ environment).

Usage (defaults are the server paths used in this project):
    python make_report_figures.py --out_dir /data/users/dataset/report_figures
"""
import os
import csv
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NNUNET_BREAST = [("ens_mirroring", "Ensemble + mirroring"),
                 ("ens_no_mirroring", "Ensemble, no mirroring"),
                 ("fold2_mirroring", "Single model + mirroring"),
                 ("fold2_no_mirroring", "Single model, no mirroring")]


def read_col(path, col):
    with open(path) as f:
        return np.array([float(r[col]) for r in csv.DictReader(f)])


def stats_line(name, x):
    return (f"{name:46s} n={len(x):4d} mean={x.mean():.4f} median={np.median(x):.4f} p5={np.percentile(x, 5):.4f} "
            f"p25={np.percentile(x, 25):.4f} p75={np.percentile(x, 75):.4f} min={x.min():.4f} "
            f"<0.5:{int((x < 0.5).sum())} >=0.8:{int((x >= 0.8).sum())}")


def hist(ax, x, title):
    ax.hist(x, bins=20, range=(0, 1), color="steelblue", edgecolor="black", alpha=0.85)
    ax.axvline(x.mean(), color="red", linestyle="--", label=f"mean {x.mean():.3f}")
    ax.axvline(np.median(x), color="blue", linestyle="--", label=f"median {np.median(x):.3f}")
    ax.set_title(f"{title} (n={len(x)})", fontsize=10)
    ax.set_xlabel("per-image Dice")
    ax.set_ylabel("images")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(True, alpha=0.3, axis="y")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--brest_dir", default="/data/users/dataset/brest_dataset004")
    p.add_argument("--fold2_mirroring_dir", default="/data/users/dataset/eval_fold2_mirroring")
    p.add_argument("--fold2_no_mirroring_dir", default="/data/users/dataset/eval_fold2_no_mirroring")
    p.add_argument("--unetpp_csv", default="~/codes/unetpp/results_seed42/breast_eval/breast_per_image_dice.csv")
    p.add_argument("--out_dir", required=True)
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    lines = ["Distribution statistics (per-image values; Dice and IoU as stored by the evaluation scripts)", ""]

    # ---- nnU-Net, BrEaST, 4 configurations
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    lines.append("nnU-Net, BrEaST (252 images with lesion masks)")
    for ax, (tag, label) in zip(axes.ravel(), NNUNET_BREAST):
        path = os.path.join(args.brest_dir, f"eval_{tag}", "per_image_metrics.csv")
        if not os.path.exists(path):
            print("missing:", path); ax.set_title(f"{label}: file missing"); continue
        dice, iou = read_col(path, "dice"), read_col(path, "iou")
        hist(ax, dice, label)
        lines += [stats_line(f"{label} - Dice", dice), stats_line(f"{label} - IoU", iou)]
    fig.suptitle("nnU-Net (Dataset004) on BrEaST: per-image Dice")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, "nnunet_breast_dice_hist.png"), dpi=150)
    plt.close(fig)

    # ---- nnU-Net, BUS-BRA fold 2 validation
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    lines += ["", "nnU-Net, BUS-BRA validation, fold 2 (374 images)"]
    for ax, (d, label) in zip(axes, [(args.fold2_mirroring_dir, "Fold 2, mirroring"),
                                     (args.fold2_no_mirroring_dir, "Fold 2, no mirroring")]):
        path = os.path.join(d, "per_image_metrics.csv")
        if not os.path.exists(path):
            print("missing:", path); ax.set_title(f"{label}: file missing"); continue
        dice, iou = read_col(path, "dice"), read_col(path, "iou")
        hist(ax, dice, label)
        lines += [stats_line(f"{label} - Dice", dice), stats_line(f"{label} - IoU", iou)]
    fig.suptitle("nnU-Net (Dataset004) on BUS-BRA validation, fold 2: per-image Dice")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, "nnunet_busbra_fold2_dice_hist.png"), dpi=150)
    plt.close(fig)

    # ---- UNet++, BrEaST (Dice only in the file; IoU = Dice / (2 - Dice) per image)
    path = os.path.expanduser(args.unetpp_csv)
    lines += ["", "UNet++ (final seeded run, fold 4, TTA + post-processing), BrEaST (252 images)"]
    if os.path.exists(path):
        dice = read_col(path, "dice")
        iou = dice / (2 - dice)
        fig, ax = plt.subplots(figsize=(6, 4.2))
        hist(ax, dice, "UNet++ on BrEaST")
        fig.tight_layout()
        fig.savefig(os.path.join(args.out_dir, "unetpp_breast_dice_hist.png"), dpi=150)
        plt.close(fig)
        lines += [stats_line("UNet++ - Dice", dice), stats_line("UNet++ - IoU (derived from Dice)", iou),
                  f"UNet++ images with Dice exactly 0: {int((dice == 0).sum())}"]
    else:
        print("missing:", path)

    text = "\n".join(lines)
    with open(os.path.join(args.out_dir, "distribution_stats.txt"), "w") as f:
        f.write(text + "\n")
    print(text)
    print(f"\nSaved figures and distribution_stats.txt -> {args.out_dir}")


if __name__ == "__main__":
    main()