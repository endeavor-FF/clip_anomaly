#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@File   : clip_resnet_repair.py
@Author : WangFeng
@Date   : 2025/3/13 18:54
@Desc   : 
"""
import torch
import startup.ori_clip_model_resnet as CS_CLIP
from torchvision.transforms import Compose, Resize, ToTensor, Normalize
from torchvision.transforms import InterpolationMode
import torch.nn as nn

BICUBIC = InterpolationMode.BICUBIC
from PIL import Image

# path = '/root/autodl-tmp/Visa/candle/Data/Images/Normal/0562.JPG'
# device = "cuda" if torch.cuda.is_available() else "cpu"
# model, preprocess = CS_CLIP.load("CS-RN50", device=device)
# model.eval()
# preprocess = Compose([Resize((224, 224), interpolation=BICUBIC), ToTensor(),
#                       Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))])
# pil_img = Image.open(path)
# image = preprocess(pil_img).unsqueeze(0).to(device)
# image_features = model.encode_image(image)
#
# print(f'image_features:{image_features.shape}')

'''
0.x:torch.Size([1, 3, 224, 224])
1.x:torch.Size([1, 64, 56, 56])
2.x:torch.Size([1, 256, 56, 56])
3.x:torch.Size([1, 512, 28, 28])
4.x:torch.Size([1, 1024, 14, 14])
5.x:torch.Size([1, 2048, 7, 7])
6.x:torch.Size([1, 50, 1024])
image_features:torch.Size([1, 50, 1024])
'''
a = nn.Linear(1024, 2048)
b = torch.randn(1, 50, 2048)
print(a(b).shape)
