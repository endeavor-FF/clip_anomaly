#!/bin/bash

device=0

# 定义循环所需的数组
depth=(9)
n_ctx=(12)
t_n_ctx=(4)

# 遍历数组
for i in "${!depth[@]}"; do
    for j in "${!n_ctx[@]}"; do
        ## train on the VisA train_dataset
        base_dir=${depth[$i]}_${n_ctx[$j]}_${t_n_ctx[0]}_multiscale
        save_dir=./checkpoints/${base_dir}/
        LOG=${save_dir}res.log

        # 输出日志路径（可选）
        echo "Log file: ${LOG}"

        # 执行训练脚本
        CUDA_VISIBLE_DEVICES=${device} python train.py \
            --dataset visa \
            --train_data_path /root/autodl-tmp/Visa \
            --save_path ${save_dir} \
            --features_list 6 12 18 24 \
            --image_size 518 \
            --batch_size 20 \
            --print_freq 1 \
            --epoch 15 \
            --save_freq 1 \
            --depth ${depth[$i]} \
            --n_ctx ${n_ctx[$j]} \
            --t_n_ctx ${t_n_ctx[0]}
        
        # 如果有后台进程，可以在此处等待
        # wait
    done
done


# LOG=${save_dir}"res.log"
# echo ${LOG}
# depth=(9)
# n_ctx=(12)
# t_n_ctx=(4)
# for i in "${!depth[@]}";do
#     for j in "${!n_ctx[@]}";do
#     ## train on the VisA train_dataset
#         base_dir=${depth[i]}_${n_ctx[j]}_${t_n_ctx[0]}_multiscale_visa
#         save_dir=./checkpoints/${base_dir}/
#         CUDA_VISIBLE_DEVICES=${device} python train.py --train_dataset mvtec --train_data_path /remote-home/iot_zhouqihang/data/mvdataset \
#         --save_path ${save_dir} \
#         --features_list 6 12 18 24 --image_size 518  --batch_size 8 --print_freq 1 \
#         --epoch 15 --save_freq 1 --depth ${depth[i]} --n_ctx ${n_ctx[j]} --t_n_ctx ${t_n_ctx[0]}
#     wait
#     done
# done