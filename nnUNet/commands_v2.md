# commands_v2.md nnU-Net v2: improved evaluation, timing, patient-wise retraining

Run from the nnunet/v2 folder. Paths are examples.

## 0. Environment variables must be set
echo $nnUNet_raw $nnUNet_preprocessed $nnUNet_results

## 1. Re-evaluate the existing predictions (no GPU). Must reproduce Dice 76.76 / IoU 67.33 / Precision 81.67 / Recall 78.22
python evaluate_v2.py \
  --gt_dir /data/users/dataset/nnUNet_raw/Dataset003_BUSBRA_resized/labelsTs \
  --pred_dir /data/users/dataset/nnUNet_predictions_v3 \
  --out_dir /data/users/dataset/eval_v2_dataset003

## 2. Robot module selfcheck and inference time (GPU must be idle). Dry run first
python segment_png.py \
  --model_folder /data/users/dataset/nnUNet_results/Dataset003_BUSBRA_resized/nnUNetTrainer__nnUNetPlans__2d \
  --input_dir "/data/users/dataset/Datasets/BrEaST-Lesions_USG-images/BrEaST-Lesions_USG-images_and_masks/Images" \
  --output_dir /data/users/dataset/segment_png_test \
  --selfcheck_ref_dir /data/users/dataset/nnUNet_predictions_v3 --max_images 30

python inference_time_v2.py \
  --model_folder /data/users/dataset/nnUNet_results/Dataset003_BUSBRA_resized/nnUNetTrainer__nnUNetPlans__2d \
  --images_dir /data/users/dataset/nnUNet_raw/Dataset003_BUSBRA_resized/imagesTs \
  --out_dir /data/users/dataset/inference_time_dataset003 --max_images 20 --n_warmup 3
# if it works, run again without --max_images and --n_warmup 3

## 3. New dataset: identical data, new patient-wise split
df -h /data/users/dataset
cp -r $nnUNet_raw/Dataset003_BUSBRA_resized $nnUNet_raw/Dataset004_BUSBRA_resized_pw
nnUNetv2_plan_and_preprocess -d 4 --verify_dataset_integrity
python make_patientwise_splits.py \
  --labels_dir $nnUNet_raw/Dataset004_BUSBRA_resized_pw/labelsTr \
  --out_file $nnUNet_preprocessed/Dataset004_BUSBRA_resized_pw/splits_final.json
tmux new -s train_pw
python train_v2.py --dataset_id 4
# detach: Ctrl+B, then D. Resume a stopped fold: nnUNetv2_train 4 2d <fold> --c

## 4. After training
mkdir -p /data/users/dataset/nnUNet_predictions_pw
nnUNetv2_predict -d Dataset004_BUSBRA_resized_pw \
  -i $nnUNet_raw/Dataset004_BUSBRA_resized_pw/imagesTs \
  -o /data/users/dataset/nnUNet_predictions_pw \
  -f 0 1 2 3 4 -tr nnUNetTrainer -c 2d -p nnUNetPlans
python evaluate_v2.py \
  --gt_dir $nnUNet_raw/Dataset004_BUSBRA_resized_pw/labelsTs \
  --pred_dir /data/users/dataset/nnUNet_predictions_pw \
  --out_dir /data/users/dataset/eval_v2_dataset004
# then repeat inference_time_v2.py and segment_png.py with Dataset004's model folder