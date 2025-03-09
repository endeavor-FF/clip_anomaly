#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@File   : dataset.py
@Author : WangFeng
@Date   : 2025/3/7 16:06
@Desc   :
"""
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
    ):
        self.root = root
        self.data_all = []
        meta_info = json.load(open(f"{self.root}/meta_{dataset}.json", "r"))
        meta_info = meta_info[train_data]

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
        
        # 添加loaddata函数来加载图像
        def loaddata(self, img_path):
            """加载并预处理图像数据
            
            Args:
                img_path (str): 图像路径
                
            Returns:
                PIL.Image: 加载的图像
            """
            try:
                img = Image.open(os.path.join(self.root, img_path)).convert('RGB')
                return img
            except Exception as e:
                print(f"加载图像失败 {img_path}: {str(e)}")
                return None
                
        # 在__getitem__中使用loaddata
        img = self.loaddata(img_path)
        
        if img is None:
            raise ValueError(f"无法加载图像: {img_path}")
            
        if anomaly == 0:
            img_mask = Image.fromarray(np.zeros((img.size[1], img.size[0])), mode="L")
        else:
            img_mask = (
                np.array(Image.open(os.path.join(self.root, mask_path)).convert("L"))
                > 0
            )
            img_mask = Image.fromarray(img_mask.astype(np.uint8) * 255, mode="L")

        return {
            "img_mask": img_mask,
            "cls_name": cls_name,
            "anomaly": anomaly,
            "img_path": os.path.join(self.root, img_path),
        }
