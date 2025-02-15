#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@File   : visualization.py
@Author : WangFeng
@Date   : 2025/2/14 21:29
@Desc   : 
"""
import numpy as np
import cv2
import os


def norm_map(anomaly_map_raw):
    min_val = np.min(anomaly_map_raw)
    max_val = np.max(anomaly_map_raw)
    normalized_vector = (anomaly_map_raw - min_val) / (max_val - min_val) * 255
    return normalized_vector.astype(np.uint8)


def he_cheng(img_list, size=256):
    h, w, c = img_list[0].shape
    jian = np.ones((h, 10, 3), dtype=np.uint8) * 255
    vis_con = img_list[0]
    for i in range(1, len(img_list)):
        vis_con = np.concatenate([vis_con, jian, img_list[i]], axis=1)

    vis_con = cv2.resize(vis_con, (size * len(img_list) + 10 * (len(img_list) - 1), size)).astype(np.uint8)
    return vis_con


def visual_util(anomaly_map, raw_img_path, gt, class_name, save_path):
    path = os.path.join(save_path, class_name)
    if not os.path.exists(path):
        os.makedirs(path)
    gt = gt.squeeze()  # b 1 518 518 -> b 518 518
    result = []
    raw_img = cv2.resize(cv2.imread(raw_img_path), (518, 518))
    raw_img = cv2.cvtColor(raw_img, cv2.COLOR_BGR2RGB)
    raw_img = np.asarray(raw_img, dtype=float)
    gt_img = np.asarray(gt, dtype=np.uint8)
    gt_img = gt_img * 255
    # # print(f'raw_img:{raw_img.shape}')
    # print(f'gt_img:{gt_img.shape}')
    gt_img_rgb = np.stack([gt_img] * 3, axis=-1)  # 518 518 -> 518 518 3
    result.append(raw_img)
    if len(anomaly_map.shape) == 4:
        for i in range(anomaly_map.shape[0]):
            normed_map = norm_map(anomaly_map[i, 0, :, :])
            heatmap = cv2.applyColorMap(normed_map, cv2.COLORMAP_JET)
            heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
            vis_map = (0.4 * raw_img + (1 - 0.4) * heatmap).astype(np.uint8)
            vis_map = cv2.cvtColor(vis_map, cv2.COLOR_BGR2RGB)
            # print(f'vis_map:{vis_map.shape}')  # 518 518 3
            result.append(vis_map)
    else:
        normed_map = norm_map(anomaly_map)
        heatmap = cv2.applyColorMap(normed_map, cv2.COLORMAP_JET)
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
        vis_map = (0.4 * raw_img + (1 - 0.4) * heatmap).astype(np.uint8)
        vis_map = cv2.cvtColor(vis_map, cv2.COLOR_BGR2RGB)
        result.append(vis_map)
    result.append(gt_img_rgb)
    res = he_cheng(result)
    filename = raw_img_path.split('/')[-1]  # 提取文件名 088.png
    number = filename.split('.')[0]  # 提取文件名中的数字部分 088
    cv2.imwrite(os.path.join(path, str(number)) + '.png', res)

#
# if __name__ == '__main__':
#     import torch
#
#     rand = torch.randn(4, 518, 518)
#     rand = rand.detach().cpu().numpy()
#     gt = torch.zeros(518, 518)
#     gt = gt.detach().cpu().numpy()
#     raw_img_path = '/Users/fengfeng/Desktop/new_mvtec/new_mvtec/cable/train/good/mvtec_000292.png'
#     visual_util1(rand, raw_img_path, gt, 'bottle', '/Users/fengfeng/Desktop/')
