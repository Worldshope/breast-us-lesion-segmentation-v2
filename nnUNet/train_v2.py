"""Train nnU-Net folds one after another (same behaviour as training_new.py, but no hard-coded paths).

Usage: python train_v2.py --dataset_id 4
Requires the environment variables nnUNet_raw, nnUNet_preprocessed, nnUNet_results.
"""
import os
import sys
import argparse
import subprocess


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset_id", default="4")
    p.add_argument("--config", default="2d")
    p.add_argument("--folds", nargs="+", default=["0", "1", "2", "3", "4"])
    args = p.parse_args()

    for v in ("nnUNet_raw", "nnUNet_preprocessed", "nnUNet_results"):
        if v not in os.environ:
            sys.exit(f"Environment variable {v} is not set (see commands_v2.md).")

    for fold in args.folds:
        cmd = ["nnUNetv2_train", args.dataset_id, args.config, fold]
        print("\n" + "=" * 60 + f"\nStarting fold {fold}\nCommand: {' '.join(cmd)}\n" + "=" * 60)
        if subprocess.run(cmd).returncode != 0:
            sys.exit(f"Error in fold {fold}, stopping.")
        print(f"Fold {fold} completed.")

    print("\nAll folds trained. Finding best configuration...")
    subprocess.run(["nnUNetv2_find_best_configuration", args.dataset_id, "-c", args.config])


if __name__ == "__main__":
    main()