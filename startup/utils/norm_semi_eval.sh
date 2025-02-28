SCRIPT_DIR=$(dirname "$(realpath "$0")")
# 设置 PYTHONPATH 为项目的根目录（根据项目结构调整路径）
export PYTHONPATH="$SCRIPT_DIR/../.."
echo $PYTHONPATH
python "$SCRIPT_DIR/norm-semi-evaluate.py" --val_datasets_path "/root/autodl-tmp/Mvtec" \
--val_datasets_name "mvtec" \
--ckp_path "/root/autodl-tmp/clip_anomaly/startup/train_result/clip_norm_distillation/aug_dice/cable_epoch_60.pth" \
--vis_path "/root/autodl-tmp/clip_anomaly/startup/train_result/clip_norm_distillation/aug_dice/cable_epoch_60"

#nohup bash eval.sh > 28-repair-baseline210-evaluation.log 2>&1 &