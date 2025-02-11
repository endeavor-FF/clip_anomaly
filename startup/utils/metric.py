#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@File   : metric.py
@Author : WangFeng
@Date   : 2025/1/16 15:24
@Desc   : 
"""
from sklearn.metrics import auc, roc_auc_score, average_precision_score, f1_score, precision_recall_curve, pairwise
import numpy as np
from skimage import measure


def image_level_metrics(results, metric):
    gt = results['gt_sp']
    pr1 = results['pr_sp1']
    pr2 = results['pr_sp2']
    gt = np.array(gt)
    pr1 = np.array(pr1)
    pr2 = np.array(pr2)
    if metric == 'image-auroc':
        performance1 = roc_auc_score(gt, pr1)
        performance2 = roc_auc_score(gt, pr2)
    elif metric == 'image-ap':
        performance1 = average_precision_score(gt, pr1)
        performance2 = average_precision_score(gt, pr2)

    return performance1, performance2


def cal_pro_score(masks, amaps, max_step=200, expect_fpr=0.3):
    # ref: https://github.com/gudovskiy/cflow-ad/blob/master/train.py
    binary_amaps = np.zeros_like(amaps, dtype=bool)
    min_th, max_th = amaps.min(), amaps.max()
    delta = (max_th - min_th) / max_step
    pros, fprs, ths = [], [], []
    for th in np.arange(min_th, max_th, delta):
        binary_amaps[amaps <= th], binary_amaps[amaps > th] = 0, 1
        pro = []
        for binary_amap, mask in zip(binary_amaps, masks):
            for region in measure.regionprops(measure.label(mask)):
                tp_pixels = binary_amap[region.coords[:, 0], region.coords[:, 1]].sum()
                pro.append(tp_pixels / region.area)
        inverse_masks = 1 - masks
        fp_pixels = np.logical_and(inverse_masks, binary_amaps).sum()
        fpr = fp_pixels / inverse_masks.sum()
        pros.append(np.array(pro).mean())
        fprs.append(fpr)
        ths.append(th)
    pros, fprs, ths = np.array(pros), np.array(fprs), np.array(ths)
    idxes = fprs < expect_fpr
    fprs = fprs[idxes]
    fprs = (fprs - fprs.min()) / (fprs.max() - fprs.min())
    pro_auc = auc(fprs, pros[idxes])
    return pro_auc


# def cal_pro_score(masks, amaps, max_step=200, expect_fpr=0.3):
#     # Initialize binary anomaly maps
#     binary_amaps = np.zeros_like(amaps, dtype=bool)
#     min_th, max_th = amaps.min(), amaps.max()
#     delta = (max_th - min_th) / max_step
#     pros, fprs, ths = [], [], []
#
#     for th in np.arange(min_th, max_th, delta):
#         # Update binary anomaly map based on threshold
#         binary_amaps[amaps <= th] = 0
#         binary_amaps[amaps > th] = 1
#
#         pro = []
#         for binary_amap, mask in zip(binary_amaps, masks):
#             for region in measure.regionprops(measure.label(mask)):
#                 tp_pixels = binary_amap[region.coords[:, 0], region.coords[:, 1]].sum()
#                 pro.append(tp_pixels / region.area)
#
#         # Calculate false positive rate (FPR)
#         inverse_masks = 1 - masks
#         fp_pixels = np.logical_and(inverse_masks, binary_amaps).sum()
#         fpr = fp_pixels / inverse_masks.sum()
#
#         pros.append(np.array(pro).mean())
#         fprs.append(fpr)
#         ths.append(th)
#
#     # Convert to numpy arrays
#     pros, fprs, ths = np.array(pros), np.array(fprs), np.array(ths)
#
#     # Filter fprs based on the expected fpr threshold
#     idxes = fprs < expect_fpr
#     fprs = fprs[idxes]
#     pros = pros[idxes]
#
#     # If fprs is not empty, normalize and compute AUC
#     if fprs.size > 0:  # Ensure fprs is not empty before normalization
#         fprs = (fprs - fprs.min()) / (fprs.max() - fprs.min())  # Normalize
#         pro_auc = auc(fprs, pros)
#     else:
#         pro_auc = 0  # Handle empty fprs case
#
#     return pro_auc


def pixel_level_metrics(results, metric):
    gt = results['imgs_masks']
    # gt = np.array([tensor.squeeze(dim=1).numpy() for tensor in gt], dtype=object)
    gt = np.concatenate([tensor.squeeze(dim=1).numpy() for tensor in gt], axis=0)
    pr = results['anomaly_maps']  # (200,2,518,518)
    pr2 = results['anomaly_maps1']
    # print(f'pr:{pr.shape}')  # pr:torch.Size([117, 518, 518])
    # print(f'gt:{gt.shape}')
    pr = np.array(pr)
    pr2 = np.array(pr2)
    if metric == 'pixel-auroc':
        performance1 = roc_auc_score(gt.ravel(), pr.ravel())
        performance2 = roc_auc_score(gt.ravel(), pr2.ravel())
    elif metric == 'pixel-aupro':
        if len(gt.shape) == 4:
            gt = gt.squeeze(1)
        if len(pr.shape) == 4:
            pr = pr.squeeze(1)
            pr2 = pr2.squeeze(1)

        performance1 = cal_pro_score(gt, pr)
        performance2 = cal_pro_score(gt, pr2)
    return performance1, performance2
