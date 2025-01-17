#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@File   : visualize.py
@Author : WangFeng
@Date   : 2025/1/16 23:37
@Desc   : 
"""
import cv2
import os
import numpy as np


def normalize(pred, max_value=None, min_value=None):
    if max_value is None or min_value is None:
        return (pred - pred.min()) / (pred.max() - pred.min())
    else:
        return (pred - min_value) / (max_value - min_value)


def apply_ad_scoremap(image, scoremap, alpha=0.5):
    np_image = np.asarray(image, dtype=float)
    scoremap = (scoremap * 255).astype(np.uint8)
    scoremap = cv2.applyColorMap(scoremap, cv2.COLORMAP_JET)
    scoremap = cv2.cvtColor(scoremap, cv2.COLOR_BGR2RGB)
    return (alpha * np_image + (1 - alpha) * scoremap).astype(np.uint8)


def visualizer(pathes, anomaly_map, img_size, save_path, cls_name, cls_type, gt_paths):
    save_path = os.path.join(save_path, cls_type)
    # print(anomaly_map.shape) # 177 518 518
    anomaly_map = anomaly_map.numpy()
    for idx, item in enumerate(zip(pathes, gt_paths)):
        path, gt_path = item
        img_list = []
        cls = path.split('/')[-2]  # broken_small
        save_path = os.path.join(save_path, cls)
        # filename = path.split('/')[-1]  # 000.png
        vis = cv2.cvtColor(cv2.resize(cv2.imread(path), (img_size, img_size)), cv2.COLOR_BGR2RGB)  # RGB
        img_list.append(vis)
        mask = normalize(anomaly_map[idx])
        vis_map = apply_ad_scoremap(vis, mask)
        vis_map = cv2.cvtColor(vis_map, cv2.COLOR_RGB2BGR)  # BGR
        img_list.append(vis_map)
        if gt_path != 0:
            print(f'gt_path{gt_path}')
            gt_img = cv2.cvtColor(cv2.resize(cv2.imread(gt_path), (img_size, img_size)), cv2.IMREAD_GRAYSCALE)
        else:
            print(f'gt_path11{gt_path}')
            gt_img = np.zeros((img_size, img_size, 3), dtype=np.uint8)
        img_list.append(gt_img)
        for img in img_list:
            print(img.shape)
        res_vis = he_cheng(img_list)
        if not os.path.exists(save_path):
            os.makedirs(save_path)
        save_vis = os.path.join(save_path, f'{cls_name}.png')
        cv2.imwrite(save_vis, res_vis)


def he_cheng(img_list, size=256):
    h, w, c = img_list[0].shape
    jian = np.ones((h, 10, 3), dtype=np.uint8) * 255
    vis_con = img_list[0]
    for i in range(1, len(img_list)):
        vis_con = np.concatenate([vis_con, jian, img_list[i]], axis=1)

    vis_con = cv2.resize(vis_con, (size * len(img_list) + 10 * (len(img_list) - 1), size)).astype(np.uint8)
    return vis_con
