SCRIPT_DIR=$(dirname "$(realpath "$0")")
# 设置 PYTHONPATH 为项目的根目录（根据项目结构调整路径）
export PYTHONPATH="$SCRIPT_DIR/../.."
echo $PYTHONPATH
python "$SCRIPT_DIR/repair-evaluate.py" --val_datasets_path "/root/autodl-tmp/Visa" \
--val_datasets_name "visa" \
#--ckp_path "/root/autodl-tmp/clip_anomaly/startup/train_result/clip_repair/all_loss/epoch_40.pth" \
#--vis_path "/root/autodl-tmp/clip_anomaly/startup/train_result/clip_repair/all_loss/epoch_40_capsules"

#nohup bash eval.sh > 28-repair-baseline210-evaluation.log 2>&1 &