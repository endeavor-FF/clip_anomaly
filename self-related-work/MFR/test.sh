#--------------------------- Use the pre-trained weights we provide ----------------------- 

# test on the MVTec-AD train_dataset
(
nohup python -u test.py --dataset visa --data_path /root/autodl-tmp/Visa \
--checkpoint_path ./my_exps/train_visa_123/epoch_15_group_id_2.pth \
--save_path ./results/test_mvtec_1231 --pretrained_path /root/autodl-tmp/mm/pretrain/ViT-L-14-336px.pt \
--prompt_len 2 --deep_prompt_len 1 --device_id 0 --features_list 6 12 18 24 --pretrained openai --image_size 518 \
--seed 333 --config_path ./models/model_configs/ViT-L-14-336.json --model ViT-L-14-336
) > ./log_test_visa.out 2>&1 &

# # test on the VisA train_dataset
# (
# nohup python -u test_.py --train_dataset visa --data_path ./train_dataset/mvisa/data \
# --checkpoint_path ./vcp_weight/train_mvtec/train_mvtec.pth \
# --save_path ./results/test_visa --pretrained_path ./pretrained_weight/ViT-L-14-336px.pt \
# --prompt_len 2 --deep_prompt_len 1 --device_id 1 --features_list 6 12 18 24 --pretrained openai --image_size 518 \
# --seed 333 --config_path ./ori_clip_models/model_configs/ViT-L-14-336.json --model ViT-L-14-336
# ) > ./log_test_visa.out 2>&1 &






#--------------------------- Use your own trained weights ----------------------- #

# test on the MVTec-AD train_dataset
#(
#nohup python -u test_.py --train_dataset mvtec --data_path ./train_dataset/mvisa/data \
#--checkpoint_path ./my_exps/train_visa/epoch_10_group_id_2.pth \
#--save_path ./results/test_mvtec --pretrained_path ./pretrained_weight/ViT-L-14-336px.pt \
#--prompt_len 2 --deep_prompt_len 1 --device_id 1 --features_list 6 12 18 24 --pretrained openai --image_size 518 \
#--seed 333 --config_path ./ori_clip_models/model_configs/ViT-L-14-336.json --model ViT-L-14-336
#) > ./log_test_mvtec.out 2>&1 &

# test on the VisA train_dataset
#(
#nohup python -u test_.py --train_dataset visa --data_path ./train_dataset/mvisa/data \
#--checkpoint_path ./my_exps/train_mvtec/epoch_10_group_id_2.pth \
#--save_path ./results/test_visa --pretrained_path ./pretrained_weight/ViT-L-14-336px.pt \
#--prompt_len 2 --deep_prompt_len 1 --device_id 1 --features_list 6 12 18 24 --pretrained openai --image_size 518 \
#--seed 333 --config_path ./ori_clip_models/model_configs/ViT-L-14-336.json --model ViT-L-14-336
#) > ./log_test_visa.out 2>&1 &