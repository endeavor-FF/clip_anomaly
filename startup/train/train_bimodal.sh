#!/bin/bash

# 获取当前脚本所在的目录
SCRIPT_DIR=$(dirname "$(realpath "$0")")
# 设置 PYTHONPATH 为项目的根目录（根据项目结构调整路径）
export PYTHONPATH="$SCRIPT_DIR/../.."
echo $PYTHONPATH
# 执行 train_clip_vision.py
batch_size=6
epochs=100
save_freq=5
learning_rate=1e-4
train_datasets_name='mvtec'
val_datasets_name='visa'
train_datasets_path='/root/autodl-tmp/Mvtec'
val_datasets_path='/root/autodl-tmp/Visa'
save_path="/root/autodl-tmp/clip_anomaly/startup/train_result/clip_bimodal"
experiment_name="once_20_3_23_hybird_loss"
#resume_ckp="/root/autodl-tmp/clip_anomaly/startup/train_result/clip_distillation/aug_dice/cable_epoch_40.pth"
#resume_ckp='/root/autodl-tmp/clip_anomaly/startup/train_result/clip_repair/all_loss_op/epoch_40.pth'
python "$SCRIPT_DIR/train_bimodal.py" --train_datasets_name "$train_datasets_name" \
--epochs "$epochs" \
--learning_rate "$learning_rate" \
--batch_size "$batch_size" \
--device "cuda" \
--save_path "$save_path" \
--experiment_name "$experiment_name" \
--val_datasets_name "$val_datasets_name" \
--train_datasets_path "$train_datasets_path" \
--val_datasets_path "$val_datasets_path" \
--resume_ckp "$resume_ckp" \
--save_freq "$save_freq" \

#nohup bash train_bimodal.sh > 20_once_bimodal_hybird_loss_3_23.log 2>&1 &
# 3090 once