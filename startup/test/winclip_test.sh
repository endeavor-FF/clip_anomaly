#!/bin/bash

# 获取当前脚本所在的目录
SCRIPT_DIR=$(dirname "$(realpath "$0")")

# 设置 PYTHONPATH 为项目的根目录（根据项目结构调整路径）
export PYTHONPATH="$SCRIPT_DIR/../.."
echo $PYTHONPATH
# 执行 winclip_test.py
data_path="/root/autodl-tmp/Mvtec"
batch_size=32
#mvtec_classes=('carpet' 'grid' 'leather' 'tile' 'wood' 'bottle' 'cable' 'capsule' 'hazelnut' 'metal_nut' 'pill' \
#               'screw' 'toothbrush' 'transistor' 'zipper')
mvtec_classes=('metal_nut' 'pill' \
               'screw' 'toothbrush' 'transistor' 'zipper')
scales_switch="false"
device=cuda
save_path="/root/autodl-tmp/clip_anomaly/startup/test_result"
experiment_name="clip_sur_6_12_18_24"
# 遍历数组
for item in "${mvtec_classes[@]}"; do
    python "$SCRIPT_DIR/winclip_test.py" --data_path "$data_path" --batch_size "$batch_size" --class-name "$item" \
    --scales_switch "$scales_switch" --device "cuda" --save_path "$save_path" --vis "true" \
    --experiment_name "$experiment_name"
done