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

from PIL import Image, ImageFilter, ImageEnhance, ImageDraw
import numpy as np
import random

dict_normal_reference = {
    'bottle': '/root/autodl-tmp/Mvtec/bottle/train/good/000.png',
    'grid': '/root/autodl-tmp/Mvtec/grid/train/good/000.png',
    'transistor': '/root/autodl-tmp/Mvtec/transistor/train/good/000.png',
    'cable': '/root/autodl-tmp/Mvtec/cable/train/good/000.png',
    'hazelnut': '/root/autodl-tmp/Mvtec/hazelnut/train/good/000.png',
    'screw': '/root/autodl-tmp/Mvtec/screw/train/good/000.png',
    'wood': '/root/autodl-tmp/Mvtec/wood/train/good/000.png',
    'capsule': '/root/autodl-tmp/Mvtec/capsule/train/good/000.png',
    'leather': '/root/autodl-tmp/Mvtec/leather/train/good/000.png',
    'metal_nut': '/root/autodl-tmp/Mvtec/metal_nut/train/good/000.png',
    'tile': '/root/autodl-tmp/Mvtec/tile/train/good/000.png',
    'zipper': '/root/autodl-tmp/Mvtec/zipper/train/good/000.png',
    'carpet': '/root/autodl-tmp/Mvtec/carpet/train/good/000.png',
    'pill': '/root/autodl-tmp/Mvtec/pill/train/good/000.png',
    'toothbrush': '/root/autodl-tmp/Mvtec/toothbrush/train/good/000.png'
}


# dict_normal_reference = {
#     'bottle': '/Users/fengfeng/Desktop/new_mvtec/new_mvtec/bottle/train/good/mvtec_good_000272.png',
#     'grid': '/Users/fengfeng/Desktop/new_mvtec/new_mvtec/grid/train/good/mvtec_001414.png',
#     'transistor': '/Users/fengfeng/Desktop/new_mvtec/new_mvtec/transistor/train/good/000.png',
#     'cable': '/Users/fengfeng/Desktop/new_mvtec/new_mvtec/cable/train/good/mvtec_000292.png',
#     'hazelnut': '/Users/fengfeng/Desktop/new_mvtec/new_mvtec/hazelnut/train/good/mvtec_001756.png',
#     'screw': '/Users/fengfeng/Desktop/new_mvtec/new_mvtec/screw/train/good/mvtec_003395.png',
#     'wood': '/Users/fengfeng/Desktop/new_mvtec/new_mvtec/wood/train/good/000.png',
#     'capsule': '/Users/fengfeng/Desktop/new_mvtec/new_mvtec/capsule/train/good/mvtec_000666.png',
#     'leather': '/Users/fengfeng/Desktop/new_mvtec/new_mvtec/leather/train/good/mvtec_002257.png',
#     'metal_nut': '/Users/fengfeng/Desktop/new_mvtec/new_mvtec/metal_nut/train/good/mvtec_002626.png',
#     'tile': '/Users/fengfeng/Desktop/new_mvtec/new_mvtec/tile/train/good/mvtec_003875.png',
#     'zipper': '/Users/fengfeng/Desktop/new_mvtec/new_mvtec/zipper/train/good/000.png',
#     'carpet': '/Users/fengfeng/Desktop/new_mvtec/new_mvtec/carpet/train/good/mvtec_001017.png',
#     'pill': '/Users/fengfeng/Desktop/new_mvtec/new_mvtec/pill/train/good/mvtec_002961.png',
#     'toothbrush': '/Users/fengfeng/Desktop/new_mvtec/new_mvtec/toothbrush/train/good/mvtec_004224.png'
# }


def region_augmentation_pil_center(image,
                                   prob_dist=[0.35, 0.35, 0, 0.3],
                                   min_size=0.1,
                                   max_size=0.3,
                                   base_radius=5,
                                   base_sigma=3,
                                   adaptive_blur=True):
    """
    中心区域增强版本（只作用于图像中心80%区域）

    参数说明：
    - 所有尺寸参数均相对于原始图像尺寸
    - 增强操作仅发生在中心80%×80%区域
    """
    img = image.copy()
    w, h = img.size

    # 计算中心区域
    center_size = int(w * 0.6)  # 224*0.8=179
    start_x = (w - center_size) // 2  # (224-179)//2=22
    start_y = (h - center_size) // 2

    # 初始化掩膜
    mask = Image.new('L', (w, h), 0)
    draw = ImageDraw.Draw(mask)

    # 生成随机区域参数（相对于中心区域）
    cut_w = max(1, int(w * random.uniform(min_size, max_size)))
    cut_h = max(1, int(h * random.uniform(min_size, max_size)))

    # 限制区域坐标必须在中心范围内
    x = random.randint(start_x, start_x + center_size - cut_w - 1)
    y = random.randint(start_y, start_y + center_size - cut_h - 1)

    # 选择增强类型
    aug_type = random.choices(
        ['black', 'white', 'gaussian', 'cutpaste'],
        weights=prob_dist,
        k=1
    )[0]

    # 处理不同增强类型
    if aug_type == 'cutpaste':
        # 生成粘贴位置（也必须在中心区域）
        paste_x = random.randint(start_x, start_x + center_size - cut_w - 1)
        paste_y = random.randint(start_y, start_y + center_size - cut_h - 1)

        # 执行剪切粘贴
        patch = img.crop((x, y, x + cut_w, y + cut_h))
        temp_img = img.copy()
        temp_img.paste(patch, (paste_x, paste_y))
        img = temp_img

        # 标记粘贴区域
        mask_region = (paste_x, paste_y, paste_x + cut_w, paste_y + cut_h)
    else:
        # 处理本地区域增强
        roi = img.crop((x, y, x + cut_w, y + cut_h))

        if aug_type == 'black':
            processed = Image.new('RGB', (cut_w, cut_h), (0, 0, 0))
        elif aug_type == 'white':
            processed = Image.new('RGB', (cut_w, cut_h), (255, 255, 255))
        elif aug_type == 'gaussian':
            # 自适应模糊参数
            if adaptive_blur:
                area_ratio = (cut_w * cut_h) / (w * h)
                radius = base_radius * 2.5 if area_ratio < 0.01 else base_radius
                sigma = base_sigma * 2 if area_ratio < 0.01 else base_sigma
            else:
                radius, sigma = base_radius, base_sigma

            processed = roi.filter(ImageFilter.GaussianBlur(radius=radius))

        img.paste(processed, (x, y))
        # 标记原区域
        mask_region = (x, y, x + cut_w, y + cut_h)

    # 绘制掩膜区域
    draw.rectangle(mask_region, fill=255)

    return img, aug_type, mask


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
        normal_img = Image.open(dict_normal_reference[data['cls_name']])
        augment_img, _, aug_mask = region_augmentation_pil_center(img)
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
        normal_img = self.transform(normal_img) if self.transform is not None else normal_img
        augment_img = self.transform(augment_img) if self.transform is not None else augment_img
        img_mask = self.target_transform(
            img_mask) if self.target_transform is not None and img_mask is not None else img_mask
        aug_mask = self.target_transform(
            aug_mask) if self.target_transform is not None and aug_mask is not None else aug_mask
        img_mask = [] if img_mask is None else img_mask
        return {'img': img, 'img_mask': img_mask, 'normal_img': normal_img, 'cls_name': cls_name, 'anomaly': anomaly,
                'img_path': os.path.join(self.root, img_path), 'mask_path': os.path.join(self.root, mask_path),
                'augment_img': augment_img, 'aug_mask': aug_mask}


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
                'img_path': os.path.join(self.root, img_path), 'mask_path': os.path.join(self.root, mask_path)}
