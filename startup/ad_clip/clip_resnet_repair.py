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

device = "cuda" if torch.cuda.is_available() else "cpu"
model, preprocess = CS_CLIP.load("CS-RN50", device=device)
model.eval()
print(model)
