#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@File   : evaluate.py
@Author : WangFeng
@Date   : 2025/2/9 16:23
@Desc   : 
"""
import torch
import numpy as np
from loguru import logger
from startup.utils import image_level_metrics, pixel_level_metrics
from tabulate import tabulate
import time
from collections import defaultdict
from scipy.ndimage import gaussian_filter
from tqdm import tqdm


def evaluate(val_dataloader, model, device):
    model.eval()
    start_time = time.time()
    content = ''
    results = defaultdict(lambda: defaultdict(list))
    val_dataloader_tqdm = tqdm(val_dataloader)
    p = ''
    for idx, items in enumerate(val_dataloader_tqdm):
        img = items['img']
        gt = items['img_mask']
        img_name = items['cls_name']
        label = items['anomaly']
        img = img.to(device)
        idx += 1
        if p == '':
            p = img_name[0]
        if p != img_name[0]:
            break
        # if model.precision == 'fp16':
        #     img = img.half()
        print(img.shape, img_name)
        scores_map_lst, class_map = model(img, img_name)

        if isinstance(scores_map_lst, list):
            scores_map = torch.stack(scores_map_lst)  # (4,12,518,518)
            scores_map = scores_map.sum(dim=0)  # (12,518,518)
            class_map = class_map.detach().cpu()
            scores_map = scores_map.detach().cpu()
        elif isinstance(scores_map_lst, np.ndarray):
            class_map = class_map.tolist()
            scores_map = scores_map_lst

        gt[gt > 0.5], gt[gt <= 0.5] = 1, 0
        # print(img_name)
        results[img_name[0]]['imgs_masks'].append(gt)
        results[img_name[0]]['gt_sp'].extend(label.detach().cpu())
        results[img_name[0]]['pr_sp'].extend(class_map)  # 图片级
        scores_map = torch.stack(
            [torch.from_numpy(gaussian_filter(i, sigma=4)) for i in scores_map], dim=0)
        results[img_name[0]]['anomaly_maps'].append(scores_map)  # 像素级

    end_time = time.time()
    elapsed_time = end_time - start_time
    logger.info(f"推理时间:{elapsed_time:.2f} seconds\n%s")
    content += f"推理时间:{elapsed_time:.2f} seconds\n%s"
    start_time = time.time()
    # 指标汇总
    table_ls = []

    obj_list = list(results.keys())
    pixel_auroc_lst = []
    pixel_aupro_lst = []
    image_ap_lst = []
    image_auroc_lst = []
    for obj in obj_list:
        table = []
        table.append(obj)
        results[obj]['anomaly_maps'] = torch.cat(results[obj]['anomaly_maps']).detach().cpu()
        image_auroc = image_level_metrics(results[obj], "image-auroc")
        image_ap = image_level_metrics(results[obj], "image-ap")
        pixel_auroc = pixel_level_metrics(results[obj], "pixel-auroc")
        pixel_aupro = pixel_level_metrics(results[obj], "pixel-aupro")
        table.append(str(np.round(pixel_auroc * 100, decimals=1)))
        table.append(str(np.round(pixel_aupro * 100, decimals=1)))
        table.append(str(np.round(image_auroc * 100, decimals=1)))
        table.append(str(np.round(image_ap * 100, decimals=1)))
        pixel_auroc_lst.append(image_auroc * 100)
        pixel_aupro_lst.append(pixel_aupro * 100)
        image_ap_lst.append(image_ap * 100)
        image_auroc_lst.append(image_auroc * 100)
        table_ls.append(table)
    table_ls.append(['mean', str(np.round(np.mean(pixel_auroc_lst), decimals=1)),
                     str(np.round(np.mean(pixel_aupro_lst), decimals=1)),
                     str(np.round(np.mean(image_auroc_lst), decimals=1)),
                     str(np.round(np.mean(image_ap_lst), decimals=1))])
    result = tabulate(table_ls, headers=['objects', 'pixel_auroc', 'pixel_aupro', 'image_auroc', 'image_ap'],
                      tablefmt="pipe")
    end_time = time.time()
    elapsed_time = end_time - start_time
    logger.info(f"计算指标时间:{elapsed_time:.2f} seconds\n%s")
    content += f"计算指标时间:{elapsed_time:.2f} seconds\n%s"
    logger.info(f"指标\n%s{result}")
    content += f"指标:\n{result}"
    return np.mean(pixel_auroc_lst), np.mean(pixel_aupro_lst), np.mean(image_ap_lst), np.mean(image_auroc_lst), content
