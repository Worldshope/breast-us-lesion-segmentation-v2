"""inference_time_v2.py  nnU-Net inference time, in memory, model loaded once.

Measured per image: nnU-Net preprocessing + network forward (all folds) + resampling back to input shape.
Excluded: reading files from disk (done before timing) and PNG->NIfTI conversion. The first --n_warmup images are not counted.

Usage:
    python inference_time_v2.py --model_folder <.../nnUNetTrainer__nnUNetPlans__2d> --images_dir <imagesTs> --out_dir <folder>
Dry run first: add --max_images 20 --n_warmup 3
"""
import os
import csv
import copy
import json
import time
import argparse
from importlib.metadata import version
import numpy as np
import torch
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
from nnunetv2.imageio.simpleitk_reader_writer import SimpleITKIO

CONFIGS = [
    ("ensemble5_mirroring", (0, 1, 2, 3, 4), True),
    ("ensemble5_no_mirroring", (0, 1, 2, 3, 4), False),
    ("fold0_mirroring", (0,), True),
    ("fold0_no_mirroring", (0,), False),
]


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def stats(t_ms):
    return {"n_images": int(len(t_ms)), "mean_ms": float(t_ms.mean()), "std_ms": float(t_ms.std()),
            "median_ms": float(np.median(t_ms)), "p95_ms": float(np.percentile(t_ms, 95)),
            "min_ms": float(t_ms.min()), "max_ms": float(t_ms.max())}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_folder", required=True)
    p.add_argument("--images_dir", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--n_warmup", type=int, default=10)
    p.add_argument("--max_images", type=int, default=0)
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    files = sorted(f for f in os.listdir(args.images_dir) if f.endswith("_0000.nii.gz"))
    if args.max_images:
        files = files[:args.max_images]
    reader = SimpleITKIO()
    images = [reader.read_images([os.path.join(args.images_dir, f)]) for f in files]   # read before timing

    result = {"device": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
              "torch": torch.__version__, "nnunetv2": version("nnunetv2"),
              "n_images_total": len(files), "n_warmup": args.n_warmup, "configs": {}}

    for tag, folds, mirroring in CONFIGS:
        predictor = nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=mirroring,
                                    perform_everything_on_device=(device.type == "cuda"), device=device,
                                    verbose=False, verbose_preprocessing=False, allow_tqdm=False)
        predictor.initialize_from_trained_model_folder(args.model_folder, use_folds=folds,
                                                       checkpoint_name="checkpoint_final.pth")
        times = []
        for i, (img, props) in enumerate(images):
            props = copy.deepcopy(props)
            sync(device); t0 = time.perf_counter()
            predictor.predict_single_npy_array(img, props, None, None, False)
            sync(device); t1 = time.perf_counter()
            if i >= args.n_warmup:
                times.append(t1 - t0)
        t_ms = np.array(times) * 1000
        result["configs"][tag] = {"folds": list(folds), "mirroring": mirroring, **stats(t_ms)}
        with open(os.path.join(args.out_dir, f"times_{tag}.csv"), "w", newline="") as f:
            w = csv.writer(f); w.writerow(["image", "time_ms"])
            for name, t in zip(files[args.n_warmup:], t_ms):
                w.writerow([name, f"{t:.2f}"])
        s = result["configs"][tag]
        print(f"{tag:24s}: {s['mean_ms']:.1f} ± {s['std_ms']:.1f} ms (median {s['median_ms']:.1f}, p95 {s['p95_ms']:.1f}, n={s['n_images']})")
        del predictor
        if device.type == "cuda":
            torch.cuda.empty_cache()

    with open(os.path.join(args.out_dir, "inference_time_summary.json"), "w") as f:
        json.dump(result, f, indent=2)
    print(f"Saved to {args.out_dir}")


if __name__ == "__main__":
    main()