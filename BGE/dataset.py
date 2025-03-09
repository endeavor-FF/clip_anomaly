#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@File   : dataset.py
@Author : WangFeng
@Date   : 2025/3/7 16:06
@Desc   :
"""
import torch
from PIL import Image
import torch.utils.data as data
import json
import os
import numpy as np

state_level_normal_prompts = [
    '{}',
    'flawless {}',

    '{} without defect',
    '{} without damage'
]
'''
    'perfect {}',
    'unblemished {}',
    '{} without flaw',
'''

state_level_abnormal_prompts = [
    'damaged {}',
    '{} with flaw',
    '{} with defect',
    '{} with damage',
]
template_level_prompts = [
    'a photo of a large {}',
    'a photo of the large {}',
    'a photo of the {} for visual inspection',
    'a photo of a {} for visual inspection',
    'a photo of the {} for anomaly detection',
    'a photo of a {} for anomaly detection'
]


class MVTecDataset(data.Dataset):
    def __init__(
            self,
            root,
            dataset="mvtec",
            product_list=None,
            train_data="test",
            target_trans=None,
    ):
        self.root = root
        self.data_all = []
        meta_info = json.load(open(f"{self.root}/meta_{dataset}.json", "r"))
        meta_info = meta_info[train_data]
        self.target_trans = target_trans

        if product_list is not None:
            keys = meta_info.keys()
            keys = list(keys)
            for product in product_list:
                assert product in keys
            for key in keys:
                if key not in product_list:
                    del meta_info[key]

        self.cls_names = list(meta_info.keys())

        for index, cls_name in enumerate(self.cls_names):
            self.data_all.extend(meta_info[cls_name])

        self.length = len(self.data_all)

    def __len__(self):
        return self.length

    def get_cls_names(self):
        return self.cls_names

    def __getitem__(self, index):
        data = self.data_all[index]
        img_path, mask_path, cls_name, specie_name, anomaly = (
            data["img_path"],
            data["mask_path"],
            data["cls_name"],
            data["specie_name"],
            data["anomaly"],
        )
        img = Image.open(os.path.join(self.root, img_path))
        if anomaly == 0:
            img_mask = Image.fromarray(np.zeros((img.size[1], img.size[0])), mode="L")
        else:
            img_mask = (
                    np.array(Image.open(os.path.join(self.root, mask_path)).convert("L"))
                    > 0
            )
            img_mask = Image.fromarray(img_mask.astype(np.uint8) * 255, mode="L")

        # 将PIL图像转换为张量
        img_mask = torch.from_numpy(np.array(img_mask)).float()

        return {
            "img_mask": img_mask if self.target_trans is not None else img_mask,
            "cls_name": cls_name,
            "anomaly": anomaly,
            "img_path": os.path.join(self.root, img_path),  # 只返回路径，不返回PIL图像
        }
