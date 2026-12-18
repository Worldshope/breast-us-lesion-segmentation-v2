"""inference_time_v3.py  Stage-wise latency of the nnU-Net pipeline (in memory, model loaded once, one image at a time).

NOT TESTED. Does not modify inference_time_v2.py or segment_png.py; it imports helper functions from segment_png.py
(must be in the same folder).

The three nnU-Net stages are the same ones that predictor.predict_single_npy_array runs internally (nnunetv2 2.8.1):
    1. PreprocessAdapterFromNpy + next(ppa)                      -> nnU-Net preprocessing
    2. predict_logits_from_preprocessed_data(...).cpu()          -> network only (all folds, mirroring if on)
    3. convert_predicted_logits_to_segmentation_with_correct_shape -> resampling / argmax postprocessing
Columns written per image (ms):
    pre_png_ms   min-max + resize to 320x320 + orientation (segment_png.py functions)
    pre_nnunet_ms, net_ms, post_nnunet_ms
    post_png_ms  orientation back + nearest resize to original PNG size
    network_only_ms = net_ms
    end_to_end_ms   = PNG array received -> final mask at original size (pre_png + all stages + post_png)
GPU is synchronised before every timestamp. nvidia-smi is saved before and after each configuration.

Usage (dry run first):
    python inference_time_v3.py --model_folder <.../nnUNetTrainer__nnUNetPlans__2d> --input_dir <PNG folder> \
        --out_dir <folder> --max_images 20 --n_warmup 3
"""
import os
import csv
import json
import time
import argparse
import subprocess
from importlib.metadata import version
import cv2
import numpy as np
import torch
import nnunetv2.inference.predict_from_raw_data as prd
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
from segment_png import min_max_resize, to_nnunet_array, from_nnunet_mask

CONFIGS = [
    ("ensemble5_mirroring", (0, 1, 2, 3, 4), True),
    ("ensemble5_no_mirroring", (0, 1, 2, 3, 4), False),
    ("fold2_mirroring", (2,), True),
    ("fold2_no_mirroring", (2,), False),
]
STAGES = ["pre_png_ms", "pre_nnunet_ms", "net_ms", "post_nnunet_ms", "post_png_ms", "end_to_end_ms"]


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def stats(x):
    return {"n": int(len(x)), "mean_ms": float(x.mean()), "std_ms": float(x.std()),
            "median_ms": float(np.median(x)), "p95_ms": float(np.percentile(x, 95)),
            "min_ms": float(x.min()), "max_ms": float(x.max())}


def smi(path):
    try:
        out = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=30).stdout
    except Exception as e:
        out = f"nvidia-smi failed: {e}"
    with open(path, "w") as f:
        f.write(out)


def timed_segment(predictor, gray, device):
    """Returns (mask, dict of stage times in ms)."""
    h, w = gray.shape
    sync(device); t0 = time.perf_counter()
    arr = to_nnunet_array(min_max_resize(gray))
    sync(device); t1 = time.perf_counter()

    ppa = prd.PreprocessAdapterFromNpy([arr], [None], [{"spacing": [1.0, 1.0, 1.0]}], [None],
                                       predictor.plans_manager, predictor.dataset_json,
                                       predictor.configuration_manager, num_threads_in_multithreaded=1,
                                       verbose=False)
    dct = next(ppa)
    sync(device); t2 = time.perf_counter()

    logits = predictor.predict_logits_from_preprocessed_data(dct["data"]).cpu()
    sync(device); t3 = time.perf_counter()

    seg = prd.convert_predicted_logits_to_segmentation_with_correct_shape(
        logits, predictor.plans_manager, predictor.configuration_manager, predictor.label_manager,
        dct["data_properties"], return_probabilities=False)
    sync(device); t4 = time.perf_counter()

    mask = cv2.resize(from_nnunet_mask(seg), (w, h), interpolation=cv2.INTER_NEAREST)
    sync(device); t5 = time.perf_counter()

    ms = lambda a, b: (b - a) * 1000
    return mask, {"pre_png_ms": ms(t0, t1), "pre_nnunet_ms": ms(t1, t2), "net_ms": ms(t2, t3),
                  "post_nnunet_ms": ms(t3, t4), "post_png_ms": ms(t4, t5), "end_to_end_ms": ms(t0, t5)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_folder", required=True)
    p.add_argument("--input_dir", required=True, help="folder with grayscale-readable PNG images")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--n_warmup", type=int, default=10)
    p.add_argument("--repeats", type=int, default=1, help="how many times the image list is passed after warm-up")
    p.add_argument("--max_images", type=int, default=0)
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    names = sorted(f for f in os.listdir(args.input_dir) if f.lower().endswith(".png"))
    if args.max_images:
        names = names[:args.max_images]
    grays = [cv2.imread(os.path.join(args.input_dir, n), cv2.IMREAD_GRAYSCALE) for n in names]  # read before timing

    result = {"device": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
              "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
              "torch": torch.__version__, "nnunetv2": version("nnunetv2"),
              "n_images": len(names), "n_warmup": args.n_warmup, "repeats": args.repeats, "configs": {}}

    for tag, folds, mirroring in CONFIGS:
        predictor = nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=mirroring,
                                    perform_everything_on_device=(device.type == "cuda"), device=device,
                                    verbose=False, verbose_preprocessing=False, allow_tqdm=False)
        predictor.initialize_from_trained_model_folder(args.model_folder, use_folds=folds,
                                                       checkpoint_name="checkpoint_final.pth")
        smi(os.path.join(args.out_dir, f"nvidia_smi_before_{tag}.txt"))
        for g in grays[:args.n_warmup]:                      # warm-up, not counted
            timed_segment(predictor, g, device)

        rows = []
        for rep in range(args.repeats):
            for name, g in zip(names, grays):
                _, t = timed_segment(predictor, g, device)
                rows.append([name, rep] + [f"{t[k]:.3f}" for k in STAGES])
        smi(os.path.join(args.out_dir, f"nvidia_smi_after_{tag}.txt"))

        with open(os.path.join(args.out_dir, f"times_{tag}.csv"), "w", newline="") as f:
            w = csv.writer(f); w.writerow(["image", "repeat"] + STAGES)
            w.writerows(rows)

        cols = {k: np.array([float(r[2 + i]) for r in rows]) for i, k in enumerate(STAGES)}
        result["configs"][tag] = {"folds": list(folds), "mirroring": mirroring,
                                  **{k: stats(v) for k, v in cols.items()}}
        n, e = cols["net_ms"], cols["end_to_end_ms"]
        print(f"{tag:24s} network-only median {np.median(n):.1f} p95 {np.percentile(n, 95):.1f} | "
              f"end-to-end median {np.median(e):.1f} p95 {np.percentile(e, 95):.1f} ms (n={len(e)})")
        del predictor
        if device.type == "cuda":
            torch.cuda.empty_cache()

    with open(os.path.join(args.out_dir, "inference_time_v3_summary.json"), "w") as f:
        json.dump(result, f, indent=2)
    print(f"Saved to {args.out_dir}")


if __name__ == "__main__":
    main()