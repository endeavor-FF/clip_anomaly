#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@File   : quick_test.py
@Author : WangFeng
@Date   : 2025/3/7 14:14
@Desc   :
"""
import torch
import torchvision.transforms as transforms
from tabulate import tabulate
from transformers import AutoModel, CLIPConfig, AutoProcessor, AutoTokenizer, CLIPImageProcessor,LlavaNextProcessor
from BGE4AS import BGE4AS
from PIL import Image
from dataset import MVTecDataset
from torch.utils.data import DataLoader
from tqdm import tqdm
from dataset import (
    template_level_prompts,
    state_level_normal_prompts,
    state_level_abnormal_prompts,
)
import numpy as np
from utils import get_scores, get_vision_scores, cal_pro_score
from sklearn.metrics import roc_auc_score
from collections import defaultdict

normal_img_path = "/root/autodl-tmp/Mvtec/bottle/train/good/000.png"
obj = 'bottle'
MODEL_NAME = "BAAI/BGE-VL-large"  # or "BAAI/BGE-VL-large"
cfg = CLIPConfig.from_pretrained("./config_large.json")
cfg.vision_config.image_size = 518
target_trans = transforms.Compose([
    transforms.Resize((518, 518)),
    transforms.CenterCrop(518),
    transforms.ToTensor()
])


def text_pooling(category):
    normal_phrases = []
    abnormal_phrases = []
    for template_prompt in template_level_prompts:
        # normal prompts
        for normal_prompt in state_level_normal_prompts:
            phrase = template_prompt.format(normal_prompt.format(category))
            normal_phrases += [phrase + "."]

        # abnormal prompts
        for abnormal_prompt in state_level_abnormal_prompts:
            phrase = template_prompt.format(abnormal_prompt.format(category))
            abnormal_phrases += [phrase + "."]
    return normal_phrases, abnormal_phrases


mvtec_dataset = MVTecDataset(
    root="/root/autodl-tmp/Mvtec", product_list=[f"{obj}"], target_trans=target_trans
)
test_dataloader = DataLoader(mvtec_dataset, batch_size=1, shuffle=True)


model = BGE4AS(cfg)
print(cfg)
# model = model.from_pretrained("openai/clip-vit-base-patch32")
# processor = AutoProcessor.from_pretrained("openai/clip-vit-base-patch32")
processor = CLIPImageProcessor(size=518, crop_size=518)
tokenizer = AutoTokenizer.from_pretrained("openai/clip-vit-base-patch32")
# print(processor)
# image = Image.open("/Users/fengfeng/Downloads/IMG_7421.PNG")
# inputs_text = tokenizer(
#     ["a photo of a cat", "a photo of a dog"], padding=True, return_tensors="pt"
# )
# inputs_vision = processor(images=image, return_tensors="pt")

# image_features = model.get_image_ori_features(**inputs_vision)

# text_features = model.get_text_features(**inputs_text)
# print(text_features.shape)  # 2 512
# print(image_features.shape)  # 1 50 512
par = tqdm(test_dataloader)
normal_img = processor(images=Image.open(normal_img_path), return_tensors="pt")
results = defaultdict(lambda: defaultdict(list))
for idx, item in enumerate(par):
    gt, cls_name, anomaly, img_path = (
        item["img_mask"],
        item["cls_name"],
        item["anomaly"],
        item["img_path"],
    )
    img = Image.open(item["img_path"][0])
    inputs_vision = processor(
        images=img, return_tensors="pt"
    )

    image_features = model.get_image_ori_features(**inputs_vision)

    if idx == 0:
        normal_text_lst, anomaly_text_lst = text_pooling(cls_name[0])
        normal_inputs_text = tokenizer(
            normal_text_lst, padding=True, return_tensors="pt"
        )
        normal_text_features = model.get_text_features(**normal_inputs_text)
        normal_text_features = torch.mean(
            normal_text_features, dim=0, keepdim=True
        ).unsqueeze(dim=1)
        anomaly_inputs_text = tokenizer(
            anomaly_text_lst, padding=True, return_tensors="pt"
        )
        anomaly_text_features = model.get_text_features(**anomaly_inputs_text)
        print(f'anomaly_text_features:{anomaly_text_features.shape}')
        anomaly_text_features = torch.mean(
            anomaly_text_features, dim=0, keepdim=True
        ).unsqueeze(dim=1)
        normal_vision_features = model.get_image_ori_features(**normal_img)

    text_features = torch.concat(
        [normal_text_features, anomaly_text_features], dim=1
    )  # 1 2 dim
    multimodal_map = get_scores(
        image_features[:, 1:, :], text_features.unsqueeze(dim=0)
    )
    vision_map = get_vision_scores(
        image_features, normal_vision_features
    )
    gt[gt > 0.5], gt[gt <= 0.5] = 1, 0
    # print(gt.shape) 1 1 224 224
    results[cls_name[0]]['imgs_masks'].append(gt)
    results[cls_name[0]]['anomaly_mul_maps'].append(multimodal_map.detach().cpu().numpy())  # (b,518,518)
    results[cls_name[0]]['anomaly_vision_maps'].append(vision_map.detach().cpu().numpy())  # (b,518,518)

table = [f'{obj}']
table_ls = []
results[obj]['anomaly_mul_maps'] = np.concatenate(results[obj]['anomaly_mul_maps'], axis=0)  # (b 518 518)
results[obj]['anomaly_vision_maps'] = np.concatenate(results[obj]['anomaly_vision_maps'], axis=0)  # (b 518 518)

gt_cal = results[obj]['imgs_masks']
gt_cal = np.concatenate([tensor.squeeze(dim=1).numpy() for tensor in gt_cal], axis=0)
pr_mul_cal = np.array(results[obj]['anomaly_mul_maps'])

pixel_mul_auroc = roc_auc_score(gt_cal.ravel(), pr_mul_cal.ravel())
print(f'pixel_mul_auroc:{pixel_mul_auroc}')

if len(gt_cal.shape) == 4:
    gt_cal = gt_cal.squeeze(1)
if len(pr_mul_cal.shape) == 4:
    pr_mul_cal = pr_mul_cal.squeeze(1)
mul_pro = cal_pro_score(gt_cal, pr_mul_cal)
print(f'mul_pro:{mul_pro}')

pr_vision_cal = np.array(results[obj]['anomaly_vision_maps'])

pixel_vision_auroc = roc_auc_score(gt_cal.ravel(), pr_vision_cal.ravel())
print(f'pixel_vision_auroc:{pixel_vision_auroc}')

if len(gt_cal.shape) == 4:
    gt_cal = gt_cal.squeeze(1)
if len(pr_vision_cal.shape) == 4:
    pr_vision_cal = pr_vision_cal.squeeze(1)
vision_pro = cal_pro_score(gt_cal, pr_vision_cal)
print(f'vision_pro:{vision_pro}')



table.append(str(np.round(pixel_mul_auroc * 100, decimals=1)))
table.append(str(np.round(mul_pro * 100, decimals=1)))
table.append(str(np.round(pixel_vision_auroc * 100, decimals=1)))
table.append(str(np.round(vision_pro * 100, decimals=1)))
table_ls.append(table)
result = tabulate(table_ls,
                  headers=['objects', 'pixel_mul_auroc', 'pixel_mul_aupro', 'pixel_vision_auroc', 'pixel_vision_aupro'],
                  tablefmt="pipe")
print(result)
