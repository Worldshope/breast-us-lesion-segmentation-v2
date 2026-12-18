"""Create a patient-wise, seeded 5-fold split file (splits_final.json) for an nnU-Net dataset.

All images of one patient (e.g. bus_0001_l and bus_0001_r) are kept in the same fold.
Usage:
    python make_patientwise_splits.py \
        --labels_dir <nnUNet_raw>/Dataset004_BUSBRA_resized_pw/labelsTr \
        --out_file <nnUNet_preprocessed>/Dataset004_BUSBRA_resized_pw/splits_final.json
"""
import os
import sys
import json
import random
import argparse
from collections import defaultdict


def patient_id(case_id):
    """bus_0001_l -> '0001' (bus_0725_s -> '0725')."""
    return case_id.split("_")[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--labels_dir", required=True)
    p.add_argument("--out_file", required=True)
    p.add_argument("--n_folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    if os.path.exists(args.out_file):
        sys.exit(f"{args.out_file} already exists, refusing to overwrite.")

    cases = sorted(f[:-len(".nii.gz")] for f in os.listdir(args.labels_dir) if f.endswith(".nii.gz"))
    groups = defaultdict(list)
    for c in cases:
        groups[patient_id(c)].append(c)

    patients = sorted(groups)
    random.Random(args.seed).shuffle(patients)
    fold_patients = [patients[i::args.n_folds] for i in range(args.n_folds)]

    splits = []
    for k in range(args.n_folds):
        val_patients = set(fold_patients[k])
        val = sorted(c for pt in val_patients for c in groups[pt])
        train = sorted(c for pt in patients if pt not in val_patients for c in groups[pt])
        splits.append({"train": train, "val": val})

    # sanity checks
    assert sorted(c for s in splits for c in s["val"]) == cases, "each case must be in exactly one validation fold"
    for s in splits:
        assert not set(s["train"]) & set(s["val"]), "train/val overlap"
        assert not {patient_id(c) for c in s["train"]} & {patient_id(c) for c in s["val"]}, "patient leakage"

    os.makedirs(os.path.dirname(args.out_file), exist_ok=True)
    with open(args.out_file, "w") as f:
        json.dump(splits, f, indent=2)

    print(f"{len(patients)} patients, {len(cases)} images, seed {args.seed}")
    for k, s in enumerate(splits):
        print(f"fold {k}: train {len(s['train'])} images, val {len(s['val'])} images, {len(fold_patients[k])} val patients")
    print("OK: no patient appears in both train and val of any fold.")


if __name__ == "__main__":
    main()