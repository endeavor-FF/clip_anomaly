#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@File   : vision_segmentation.py
@Author : WangFeng
@Date   : 2025/3/23 19:02
@Desc   : 
"""

import torch.nn as nn
import startup.ori_clip_model_resnet as CS_CLIP
from startup.ori_clip_model_resnet import Attention
import torch
from typing import List
import torchvision.transforms as transforms
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np


def visualize_anomaly_maps(prob_map, original_img, gt_mask):
    """
    可视化异常概率图、原图和真实异常掩膜，横向排列

    参数:
    - prob_map: 异常概率图 (H, W) 或 (H, W, 1)，值在 [0, 1]
    - original_img: 原图 (H, W, 3)，RGB 格式
    - gt_mask: 真实异常掩膜 (H, W)，二值图 (0 或 1)
    """
    # 创建 1x3 的子图布局
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # 1. 异常概率图
    im1 = axes[0].imshow(prob_map, cmap='jet', vmin=0, vmax=1)
    axes[0].set_title("Anomaly Probability Map", fontsize=12, pad=10)
    axes[0].axis("off")
    plt.colorbar(im1, ax=axes[0], fraction=0.046, pad=0.04)  # 添加颜色条

    # 2. 原图
    axes[1].imshow(original_img)
    axes[1].set_title("Original Image", fontsize=12, pad=10)
    axes[1].axis("off")

    # 3. 真实异常掩膜
    im3 = axes[2].imshow(gt_mask, cmap='gray', vmin=0, vmax=1)
    axes[2].set_title("Ground Truth Mask", fontsize=12, pad=10)
    axes[2].axis("off")
    plt.colorbar(im3, ax=axes[2], fraction=0.046, pad=0.04)  # 添加颜色条

    # 调整布局
    plt.tight_layout()
    plt.show()


image_size = 336
target_trans = transforms.Compose([
    transforms.Resize((image_size, image_size)),
    transforms.CenterCrop(image_size),
    transforms.ToTensor()
])
img_infer = Image.open(r'/Users/fengfeng/Desktop/mvtec/bottle/test/broken_large/000.png')
img_refer = Image.open(f'/Users/fengfeng/Desktop/mvtec/bottle/train/good/000.png')
img_gt = Image.open(r'/Users/fengfeng/Desktop/mvtec/bottle/ground_truth/broken_large/000_mask.png')
model, trans = CS_CLIP.load("CS-ViT-L/14@336px", device='cpu')
model.eval()
img_infer = trans(img_infer)
img_refer = trans(img_refer)
img_refer = img_refer.unsqueeze(0)
img_infer = img_infer.unsqueeze(0)
print(img_infer.shape, img_refer.shape)
img_infer = model.encode_image(img_infer)
img_refer = model.encode_image(img_refer)
anomaly_map = img_infer * img_refer
anomaly_map = anomaly_map.sum(-1)[:, 1:]
anomaly_map = torch.sigmoid(anomaly_map)
side = int(anomaly_map.shape[-1] ** 0.5)
anomaly_map = anomaly_map.view(-1, side, side)
anomaly_map = 1 - anomaly_map
anomaly_map = anomaly_map.squeeze().detach().cpu().numpy()
visualize_anomaly_maps(anomaly_map, Image.open('/Users/fengfeng/Desktop/mvtec/bottle/test/broken_large/000.png'),
                       Image.open('/Users/fengfeng/Desktop/mvtec/bottle/ground_truth/broken_large/000_mask.png'))
