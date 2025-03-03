#!/bin/bash

# 获取当前脚本所在的目录
SCRIPT_DIR=$(dirname "$(realpath "$0")")

# 设置 PYTHONPATH 为项目的根目录（根据项目结构调整路径）
export PYTHONPATH="$SCRIPT_DIR/../.."
echo $PYTHONPATH
# 执行 winclip_test.py
data_path="/root/autodl-tmp/Mvtec"
batch_size=1
mvtec_classes=('bottle' 'cable' 'carpet' 'grid' 'leather' 'tile' 'wood'   'capsule' 'hazelnut' 'metal_nut' 'pill' \
               'screw' 'toothbrush' 'transistor' 'zipper')
#mvtec_classes=('metal_nut' 'pill' \
#               'screw' 'toothbrush' 'transistor' 'zipper')
#visa_classes=('candle' 'capsules' 'cashew' 'chewinggum'
#                'fryum' 'macaroni1' 'macaroni2',
#                'pcb1' 'pcb2' 'pcb3' 'pcb4' 'pipe_fryum')
#visa_classes=('chewinggum'
#                'fryum' 'macaroni1' 'macaroni2',
#                'pcb1' 'pcb2' 'pcb3' 'pcb4' 'pipe_fryum')

scales_switch="false"
device=cuda
save_path="/root/autodl-tmp/clip_anomaly/startup/test_result/mvtec"
vis_path="/root/autodl-tmp/clip_anomaly/startup/test_result/winclip_visual_mvtec"
experiment_name="clip_sur_three"
# 遍历数组
for item in "${mvtec_classes[@]}"; do
    python "$SCRIPT_DIR/winclip_test.py" --data_path "$data_path" --batch_size "$batch_size" --class-name "$item" \
    --scales_switch "$scales_switch" --device "cuda" --save_path "$save_path" --vis "true" \
    --experiment_name "$experiment_name" \
    --vis_path "$vis_path"
done
#nohup bash winclip_test.sh > output_shell.log 2>&1 &