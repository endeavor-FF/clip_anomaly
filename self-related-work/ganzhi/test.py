#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@File   : test_.py
@Author : WangFeng
@Date   : 2025/1/2 10:51
@Desc   : 
"""
import AnomalyCLIP_lib
import torch
import random
import numpy as np
from utils import get_transform


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def test():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _ = AnomalyCLIP_lib.load("ViT-L/14@336px", device=device, design_details=None)
    model.eval()
    preprocess, target_transform = get_transform(1)


if __name__ == '__main__':
