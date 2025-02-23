#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@File   : dataset.py
@Author : WangFeng
@Date   : 2025/1/19 14:56
@Desc   : 
"""
import torch.utils.data as data
import json
import random
from PIL import Image
import numpy as np
import torch
import os
import copy
import albumentations as A
import torchvision.transforms as transforms

from PIL import Image, ImageFilter, ImageEnhance
import numpy as np
import random


def region_augmentation_pil(image,
                            prob_dist=[0.15, 0.15, 0.4, 0.3],
                            min_size=0.1,
                            max_size=0.3,
                            base_radius=5,
                            base_sigma=3,
                            adaptive_blur=True):
    """
    PIL版本的区域增强

    参数说明：
    - base_radius: 基础模糊半径
    - base_sigma: 基础sigma值（PIL实际使用radius=sigma）
    - adaptive_blur: 是否启用自适应模糊
    """
    img = image.copy()
    w, h = img.size

    # 生成随机区域
    cut_w = max(1, int(w * random.uniform(min_size, max_size)))
    cut_h = max(1, int(h * random.uniform(min_size, max_size)))
    x = random.randint(0, w - cut_w - 1)
    y = random.randint(0, h - cut_h - 1)

    # 选择增强类型
    aug_type = random.choices(
        ['black', 'white', 'gaussian', 'cutpaste'],
        weights=prob_dist,
        k=1
    )[0]

    if aug_type == 'cutpaste':
        # 剪切粘贴处理
        paste_x = random.randint(0, w - cut_w - 1)
        paste_y = random.randint(0, h - cut_h - 1)

        # 剪切并处理
        patch = img.crop((x, y, x + cut_w, y + cut_h))
        # patch = pil_color_jitter(patch)

        # 创建临时图像用于粘贴
        temp_img = img.copy()
        temp_img.paste(patch, (paste_x, paste_y))
        img = temp_img
    else:
        # 区域处理
        roi = img.crop((x, y, x + cut_w, y + cut_h))

        if aug_type == 'black':
            processed = Image.new('RGB', (cut_w, cut_h), (0, 0, 0))
        elif aug_type == 'white':
            processed = Image.new('RGB', (cut_w, cut_h), (255, 255, 255))
        elif aug_type == 'gaussian':
            # 自适应模糊计算
            if adaptive_blur:
                area_ratio = (cut_w * cut_h) / (w * h)
                if area_ratio < 0.01:
                    radius = int(base_radius * 2.5)
                    sigma = base_sigma * 2
                else:
                    radius = base_radius
                    sigma = base_sigma
            else:
                radius = base_radius
                sigma = base_sigma

            # 应用高斯模糊
            processed = roi.filter(ImageFilter.GaussianBlur(radius=radius))

        # 粘贴处理后的区域
        img.paste(processed, (x, y))

    return img, aug_type


class MVTecDataset(data.Dataset):
    def __init__(self, root, transform, target_transform, aug_rate=0, mode='train', train_mode='zero', aug=True,
                 dataset="mvtec", product_list=None, train_data='test'):
        self.root = root
        self.transform = transform
        self.target_transform = target_transform
        self.aug_rate = aug_rate
        self.mode = mode
        self.train_mode = train_mode
        self.aug = aug
        self.data_all = []
        meta_info = json.load(open(f'{self.root}/meta_{dataset}.json', 'r'))
        # meta_info = meta_info["test"]
        meta_info = meta_info[train_data]

        if train_mode == "zero" and product_list is not None:
            keys = meta_info.keys()
            keys = list(keys)
            for product in product_list:
                assert product in keys
            for key in keys:
                if key not in product_list:
                    del meta_info[key]

        self.img_trans = A.Compose([
            A.Rotate(limit=30, p=0.5),
            A.RandomRotate90(p=0.5),
            A.RandomBrightnessContrast(p=0.5),
            A.GaussNoise(p=0.5),
            A.OneOf([
                A.Blur(blur_limit=3, p=0.5),
                A.ColorJitter(p=0.5),
                A.GaussianBlur(p=0.5),
            ], p=0.5)
        ], is_check_shapes=False)

        self.cls_names = list(meta_info.keys())

        for index, cls_name in enumerate(self.cls_names):
            self.data_all.extend(meta_info[cls_name])

        # self.data_all = self.data_all[:200]
        self.length = len(self.data_all)

    def __len__(self):
        return self.length

    def get_cls_names(self):
        return self.cls_names

    def Trans(self, img, img_mask):
        img_mask = np.array(img_mask)
        img = np.array(img)[:, :, ::-1]
        augmentations = self.img_trans(mask=img_mask, image=img)
        img = augmentations["image"][:, :, ::-1]
        img_mask = augmentations["mask"]
        img = Image.fromarray(img.astype(np.uint8))
        img_mask = Image.fromarray(img_mask.astype(np.uint8), mode='L')
        return img, img_mask

    def combine_img(self, cls_name):
        img_paths = os.path.join(self.root, "mvtec", cls_name, 'test')
        img_ls = []
        mask_ls = []
        for i in range(4):
            defect = os.listdir(img_paths)
            # random_defect = random.choice(defect)
            random_defect = "anomaly"
            files = os.listdir(os.path.join(img_paths, random_defect))
            random_file = random.choice(files)
            img_path = os.path.join(img_paths, random_defect, random_file)
            mask_path = os.path.join(self.root, "mvtec", cls_name, 'ground_truth', random_defect,
                                     random_file.replace("bmp", "png"))
            assert (os.path.exists(img_path))
            img = Image.open(img_path)
            img_ls.append(img)
            if random_defect == 'good':
                img_mask = Image.fromarray(np.zeros((img.size[1], img.size[0])), mode='L')
            else:
                assert os.path.exists(mask_path)
                img_mask = np.array(Image.open(mask_path).convert('L')) > 0
                img_mask = Image.fromarray(img_mask.astype(np.uint8) * 255, mode='L')
            mask_ls.append(img_mask)
        # image
        image_width, image_height = img_ls[0].size
        result_image = Image.new("RGB", (2 * image_width, 2 * image_height))
        for i, img in enumerate(img_ls):
            row = i // 2
            col = i % 2
            x = col * image_width
            y = row * image_height
            result_image.paste(img, (x, y))

        # mask
        result_mask = Image.new("L", (2 * image_width, 2 * image_height))
        for i, img in enumerate(mask_ls):
            row = i // 2
            col = i % 2
            x = col * image_width
            y = row * image_height
            result_mask.paste(img, (x, y))

        return result_image, result_mask

    def __getitem__(self, index):
        data = self.data_all[index]
        img_path, mask_path, cls_name, specie_name, anomaly = data['img_path'], data['mask_path'], data['cls_name'], \
            data['specie_name'], data['anomaly']
        # random_number = random.random()
        # if random_number < self.aug_rate and self.mode == "train":
        #     img, img_mask = self.combine_img(cls_name)
        # else:
        img = Image.open(os.path.join(self.root, img_path))
        augment_img, _ = region_augmentation_pil(img)
        if anomaly == 0:
            img_mask = Image.fromarray(np.zeros((img.size[1], img.size[0])), mode='L')
        else:
            img_mask = np.array(Image.open(os.path.join(self.root, mask_path)).convert('L')) > 0
            img_mask = Image.fromarray(img_mask.astype(np.uint8) * 255, mode='L')

        # transforms
        # if self.mode == "train" and self.aug == True:
        #     img_mask = np.array(img_mask)
        #     img = np.array(img)
        #     augmentations = self.img_trans(mask=img_mask, image=img)
        #     img = augmentations["image"]
        #     img_mask = augmentations["mask"]
        #     img = Image.fromarray(img)
        #     img_mask = Image.fromarray(img_mask.astype(np.uint8), mode='L')

        # img, img_mask = self.Trans(img, img_mask)
        img = self.transform(img) if self.transform is not None else img
        augment_img = self.transform(augment_img) if self.transform is not None else augment_img
        img_mask = self.target_transform(
            img_mask) if self.target_transform is not None and img_mask is not None else img_mask
        img_mask = [] if img_mask is None else img_mask
        return {'img': img, 'img_mask': img_mask, 'cls_name': cls_name, 'anomaly': anomaly,
                'img_path': os.path.join(self.root, img_path), 'augment_img': augment_img}


class VisaDataset(data.Dataset):
    def __init__(self, root, transform, target_transform, mode='train', train_mode='zero', aug=True, product_list=None,
                 dataset="visa", train_data='test'):
        self.root = root
        self.transform = transform
        self.target_transform = target_transform
        self.aug = aug
        self.mode = mode
        self.train_mode = train_mode

        self.data_all = []
        meta_info = json.load(open(f'{self.root}/meta_{dataset}.json', 'r'))
        # meta_info = meta_info["test"]
        meta_info = meta_info[train_data]

        if train_mode == "zero" and product_list is not None:
            keys = meta_info.keys()
            keys = list(keys)
            for product in product_list:
                assert product in keys
            for key in keys:
                if key not in product_list:
                    del meta_info[key]

        self.img_trans = A.Compose([
            A.Rotate(limit=30, p=0.5),
            A.RandomRotate90(p=0.5),
            A.RandomBrightnessContrast(p=0.5),
            A.GaussNoise(p=0.5),
            A.OneOf([
                A.Blur(blur_limit=3, p=0.5),
                A.ColorJitter(p=0.5),
                A.GaussianBlur(p=0.5),
            ], p=0.5)
        ], is_check_shapes=False)

        self.cls_names = list(meta_info.keys())

        for index, cls_name in enumerate(self.cls_names):
            self.data_all.extend(meta_info[cls_name])

        # self.data_all = self.data_all[:200]
        self.length = len(self.data_all)

    def Trans(self, img, img_mask):
        img_mask = np.array(img_mask)
        img = np.array(img)[:, :, ::-1]
        augmentations = self.img_trans(mask=img_mask, image=img)
        img = augmentations["image"][:, :, ::-1]
        img_mask = augmentations["mask"]
        img = Image.fromarray(img.astype(np.uint8))
        img_mask = Image.fromarray(img_mask.astype(np.uint8), mode='L')
        return img, img_mask

    def __len__(self):
        return self.length

    def get_cls_names(self):
        return self.cls_names

    def __getitem__(self, index):
        data = self.data_all[index]
        img_path, mask_path, cls_name, specie_name, anomaly = data['img_path'], data['mask_path'], data['cls_name'], \
            data['specie_name'], data['anomaly']
        img = Image.open(os.path.join(self.root, img_path))
        if anomaly == 0:
            img_mask = Image.fromarray(np.zeros((img.size[1], img.size[0])), mode='L')
        else:
            img_mask = np.array(Image.open(os.path.join(self.root, mask_path)).convert('L')) > 0
            img_mask = Image.fromarray(img_mask.astype(np.uint8) * 255, mode='L')

        if self.mode == "train" and self.aug == True:
            img_mask = np.array(img_mask)
            img = np.array(img)
            augmentations = self.img_trans(mask=img_mask, image=img)
            img = augmentations["image"]
            img_mask = augmentations["mask"]
            img = Image.fromarray(img)
            img_mask = Image.fromarray(img_mask.astype(np.uint8), mode='L')

        # img, img_mask = self.Trans(img, img_mask)

        img = self.transform(img) if self.transform is not None else img
        img_mask = self.target_transform(
            img_mask) if self.target_transform is not None and img_mask is not None else img_mask
        img_mask = [] if img_mask is None else img_mask

        return {'img': img, 'img_mask': img_mask, 'cls_name': cls_name, 'anomaly': anomaly,
                'img_path': os.path.join(self.root, img_path)}
