"""evaluate_modes.py  UNet++ (corrected, logit output) on BrEaST in the two configurations that are timed:
  single_pass : one forward pass, sigmoid, threshold 0.5 (no TTA, no post-processing)
  tta_post    : 4-pass TTA + post-processing (identical to evaluate.py)

Does not modify evaluate.py. Per-image Dice is saved for both configurations; IoU is derived per image as
Dice / (2 - Dice). The tta_post mean must reproduce the value printed by evaluate.py (0.7597 for the final run).


Usage:
    python evaluate_modes.py --breast_dir <BrEaST root with Images/ and Masks/> --checkpoint <best_model_foldN.pth> --out_dir <folder>
"""
import os
import csv
import argparse

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from common import (BUSDataset, build_model, list_breast_cases,
                    dice_score, tta_predict, post_process_mask)


def describe(name, x):
    return (f"{name:22s} n={len(x)} mean={x.mean():.4f} std={x.std():.4f} median={np.median(x):.4f} "
            f"p5={np.percentile(x, 5):.4f} p25={np.percentile(x, 25):.4f} p75={np.percentile(x, 75):.4f} "
            f"min={x.min():.4f} <0.5:{int((x < 0.5).sum())} >=0.8:{int((x >= 0.8).sum())} ==0:{int((x == 0).sum())}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--breast_dir", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--min_area", type=int, default=100)
    args = p.parse_args()

    images_dir = os.path.join(args.breast_dir, "Images")
    masks_dir = os.path.join(args.breast_dir, "Masks")
    os.makedirs(args.out_dir, exist_ok=True)

    names, groups = list_breast_cases(images_dir, masks_dir)
    print(f"BrEaST images for test: {len(names)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(encoder_weights=None).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.eval()

    dataset = BUSDataset(images_dir, masks_dir, names, groups, augment=False, is_breast=True, mask_groups=groups)
    loader = DataLoader(dataset, batch_size=1, shuffle=False)

    dices = {"single_pass": [], "tta_post": []}
    with torch.no_grad():
        for image, mask in tqdm(loader, desc="BrEaST"):
            image = image.to(device)
            mask = mask.to(device)

            prob = torch.sigmoid(model(image))                              # single pass
            dices["single_pass"].append(dice_score(prob[0], mask[0]).item())

            out = tta_predict(model, image)                                 # 4-pass TTA + post-processing
            processed = post_process_mask(out[0, 0].cpu().numpy(), min_area=args.min_area)
            out_p = torch.from_numpy(processed).unsqueeze(0).to(device)
            dices["tta_post"].append(dice_score(out_p[0], mask[0]).item())

    print()
    for mode, values in dices.items():
        d = np.array(values)
        iou = d / (2 - d)
        with open(os.path.join(args.out_dir, f"breast_per_image_dice_{mode}.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["image", "n_masks", "dice", "iou"])
            for n, g, a, b in zip(names, groups, d, iou):
                w.writerow([n, len(g), f"{a:.6f}", f"{b:.6f}"])
        print(describe(f"{mode} Dice", d))
        print(describe(f"{mode} IoU (derived)", iou))
        print()
    print(f"Saved: breast_per_image_dice_single_pass.csv, breast_per_image_dice_tta_post.csv -> {args.out_dir}")


if __name__ == "__main__":
    main()