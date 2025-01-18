#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@File   : clip_vision.py
@Author : WangFeng
@Date   : 2025/1/17 15:00
@Desc   : 
"""
import torch.nn as nn

'''
视觉引导prompt、
'''


class CLIPVision(nn.Module):
    def __init__(self):
        super().__init__()
