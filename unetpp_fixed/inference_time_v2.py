"""inference_time_v2.py  UNet++ (ResNet34) latency, one image at a time, model loaded once.

Does not modify inference_time.py. Uses common.py of unetpp_fixed (model returns logits).
NOT TESTED by the assistant (only syntax-checked).

Two configurations are measured on the same images:
  single_pass : one forward pass, sigmoid, threshold 0.5
  tta4_post   : 4-pass TTA (as in evaluate.py) + post_process_mask(min_area)
Per image, in ms (GPU synchronised before every timestamp):
  pre_ms   gray array (H,W) -> resize 256x256 -> float -> tensor -> copy to GPU
  net_ms   network only (single pass, or 4 passes + averaging for TTA)
  post_ms  logits/probabilities -> CPU -> mask -> resize back to the original image size (nearest)
  end_to_end_ms = pre + net + post (measured as one block, from image array received to final mask)
Images are read from disk before timing. The first --n_warmup images are not counted.
nvidia-smi is saved before and after each configuration.

Usage (dry run first):
    python inference_time_v2.py --images_dir <folder with PNG images> --out_dir <folder> \
        [--checkpoint <best_model_foldN.pth>] --max_images 20 --n_warmup 3
Without --checkpoint the weights are random (fine for timing/debugging, the result is labelled).
"""
import os
import csv
import json
import time
import argparse
import subprocess

import cv2
import numpy as np
import torch

from common import build_model, tta_predict, post_process_mask

SIZE = 256


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def stats(x):
    x = np.asarray(x)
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


def run_one(model, gray, device, use_tta, min_area):
    h, w = gray.shape
    sync(device); t0 = time.perf_counter()
    img = cv2.resize(gray, (SIZE, SIZE)).astype(np.float32) / 255.0
    x = torch.from_numpy(img)[None, None].to(device)
    sync(device); t1 = time.perf_counter()

    if use_tta:
        prob = tta_predict(model, x)                 # probabilities (sigmoid applied inside)
    else:
        prob = torch.sigmoid(model(x))
    sync(device); t2 = time.perf_counter()

    prob_np = prob[0, 0].cpu().numpy()
    if use_tta:
        mask = post_process_mask(prob_np, min_area=min_area)[0].astype(np.uint8)
    else:
        mask = (prob_np > 0.5).astype(np.uint8)
    mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
    t3 = time.perf_counter()                         # everything after .cpu() is host-side, no sync needed

    ms = lambda a, b: (b - a) * 1000
    return {"pre_ms": ms(t0, t1), "net_ms": ms(t1, t2), "post_ms": ms(t2, t3), "end_to_end_ms": ms(t0, t3)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--images_dir", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--n_warmup", type=int, default=10)
    p.add_argument("--repeats", type=int, default=1, help="passes over the image list after warm-up")
    p.add_argument("--max_images", type=int, default=0)
    p.add_argument("--min_area", type=int, default=100)
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    names = sorted(f for f in os.listdir(args.images_dir) if f.lower().endswith(".png"))
    if args.max_images:
        names = names[:args.max_images]
    grays = [cv2.imread(os.path.join(args.images_dir, n), cv2.IMREAD_GRAYSCALE) for n in names]

    model = build_model(encoder_weights=None).to(device)
    if args.checkpoint:
        model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.eval()

    result = {"device": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
              "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
              "torch": torch.__version__, "input": f"1x1x{SIZE}x{SIZE}, batch size 1",
              "weights": args.checkpoint if args.checkpoint else "RANDOM (timing/debug only)",
              "n_images": len(names), "n_warmup": args.n_warmup, "repeats": args.repeats, "configs": {}}

    stage_keys = ["pre_ms", "net_ms", "post_ms", "end_to_end_ms"]
    with torch.no_grad():
        for tag, use_tta in (("single_pass", False), ("tta4_post", True)):
            smi(os.path.join(args.out_dir, f"nvidia_smi_before_{tag}.txt"))
            for g in grays[:args.n_warmup]:                      # warm-up, not counted
                run_one(model, g, device, use_tta, args.min_area)

            rows = []
            for rep in range(args.repeats):
                for name, g in zip(names, grays):
                    t = run_one(model, g, device, use_tta, args.min_area)
                    rows.append([name, rep] + [f"{t[k]:.3f}" for k in stage_keys])
            smi(os.path.join(args.out_dir, f"nvidia_smi_after_{tag}.txt"))

            with open(os.path.join(args.out_dir, f"times_{tag}.csv"), "w", newline="") as f:
                w = csv.writer(f); w.writerow(["image", "repeat"] + stage_keys); w.writerows(rows)

            cols = {k: np.array([float(r[2 + i]) for r in rows]) for i, k in enumerate(stage_keys)}
            result["configs"][tag] = {"tta": use_tta, **{k: stats(v) for k, v in cols.items()}}
            n, e = cols["net_ms"], cols["end_to_end_ms"]
            print(f"{tag:12s} network-only median {np.median(n):.1f} p95 {np.percentile(n, 95):.1f} | "
                  f"end-to-end median {np.median(e):.1f} p95 {np.percentile(e, 95):.1f} ms (n={len(e)})")

    with open(os.path.join(args.out_dir, "unetpp_inference_time_v2_summary.json"), "w") as f:
        json.dump(result, f, indent=2)
    print(f"Weights: {result['weights']}\nSaved to {args.out_dir}")


if __name__ == "__main__":
    main()
