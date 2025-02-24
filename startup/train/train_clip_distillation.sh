#!/bin/bash

# 获取当前脚本所在的目录
SCRIPT_DIR=$(dirname "$(realpath "$0")")
# 设置 PYTHONPATH 为项目的根目录（根据项目结构调整路径）
export PYTHONPATH="$SCRIPT_DIR/../.."
echo $PYTHONPATH
# 执行 train_clip_vision.py
batch_size=16
epochs=200
save_freq=20
learning_rate=1e-4
train_datasets_name='mvtec'
val_datasets_name='visa'
train_datasets_path='/root/autodl-tmp/Mvtec'
val_datasets_path='/root/autodl-tmp/Visa'
save_path="/root/autodl-tmp/clip_anomaly/startup/train_result/clip_distillation"
experiment_name="aug_12_prompt_teacher_and_aug_loss_no_filter"
#resume_ckp="/root/autodl-tmp/clip_anomaly/startup/train_result/clip_distillation/aug_12_prompt_teacher_and_aug_loss/cable_epoch_20.pth"
#resume_ckp=''
python "$SCRIPT_DIR/train_clip_distillation.py" --train_datasets_name "$train_datasets_name" \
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
--class_list "cable" \

#nohup bash train_clip_distillation.sh > continue_loss_teacher_aug_12_prompt_distillation.log 2>&1 &