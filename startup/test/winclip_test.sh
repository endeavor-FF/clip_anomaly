#!/bin/bash

# 获取当前脚本所在的目录
SCRIPT_DIR=$(dirname "$(realpath "$0")")

# 设置 PYTHONPATH 为项目的根目录（根据项目结构调整路径）
export PYTHONPATH="$SCRIPT_DIR/../.."
echo $PYTHONPATH
# 执行 winclip_test.py
data_path="/root/autodl-tmp/Mvtec"
batch_size=18
python "$SCRIPT_DIR/winclip_test.py" --data_path "$data_path" --batch_size "$batch_size"