#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@File   : quick_test.py
@Author : WangFeng
@Date   : 2025/3/7 14:14
@Desc   :
"""
import torch
from transformers import AutoModel, CLIPConfig, AutoProcessor, AutoTokenizer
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
from utils import get_scores,get_vision_scores

normal_img_path = "/root/autodl-tmp/Mvtec/bottle/train/good/000.png"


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
    root="/root/autodl-tmp/Mvtec", product_list=["bottle"]
)
test_dataloader = DataLoader(mvtec_dataset, batch_size=1, shuffle=True)
MODEL_NAME = "BAAI/BGE-VL-base"  # or "BAAI/BGE-VL-large"
cfg = CLIPConfig.from_pretrained("./config.json")
print(cfg)
model = BGE4AS(cfg)
model = model.from_pretrained("openai/clip-vit-base-patch32")
processor = AutoProcessor.from_pretrained("openai/clip-vit-base-patch32")
tokenizer = AutoTokenizer.from_pretrained("openai/clip-vit-base-patch32")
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

for idx, item in enumerate(par):
    img_mask, cls_name, anomaly, img_path = (
        item["img_mask"],
        item["cls_name"],
        item["anomaly"],
        item["img_path"],
    )
    inputs_vision = processor(
        images=Image.open(item["img_path"][0]), return_tensors="pt"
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
        image_features,normal_vision_features
    )
    print(multimodal_map.shape)
    print(vision_map.shape)

