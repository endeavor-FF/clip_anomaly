#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@File   : winclip_test.py
@Author : WangFeng
@Date   : 2025/1/15 19:35
@Desc   : 
"""
import sys
import os
import time
import numpy
from loguru import logger
from startup.dataset import get_dataloader_from_args
import argparse
from startup.ad_clip import Vanilla
import torch
from scipy.ndimage import gaussian_filter
from collections import defaultdict
from startup.utils import *

from tabulate import tabulate


def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')


def _convert_to_rgb(image):
    return image.convert('RGB')


def get_args():
    parser = argparse.ArgumentParser(description='Anomaly detection test')
    parser.add_argument('--train_dataset', type=str, default='mvtec', choices=['mvtec', 'visa'])
    parser.add_argument('--class-name', type=str, default='bottle')
    parser.add_argument(
        "--clip_model", type=str, default="ViT-L-14-336", help="model used"
    )  #
    parser.add_argument(
        "--clip_pretrained",
        type=str,
        default="openai",
        help="pretrained weight used",
    )  #
    parser.add_argument(
        "--features_list",
        type=int,
        nargs="+",
        default=[6, 12, 18, 24],
        help="features used",
    )  #
    parser.add_argument(
        "--device", type=str, default="cpu", help="running on cpu only!, default=False"
    )  #
    parser.add_argument(
        "--experiment_name", type=str, default="winclip", help="running on cpu only!, default=False"
    )  #
    parser.add_argument('--scales_switch', type=str2bool, default=False, help="Boolean flag for scales_switch")
    # args = parser.parse_args()
    # parser.add_argument('--clip_sur', type=str2bool, default=True, help="Boolean flag for scales_switch")

    parser.add_argument('--scales', nargs='+', type=int, default=(2, 3,))
    parser.add_argument("--image_size", type=int, default=518, help="image size")
    parser.add_argument('--data_path', type=str, default='/Users/fengfeng/Desktop/mvtec')  #
    parser.add_argument('--save_path', type=str, default='../test_result')  #

    # parser.add_argument('--img-resize', type=int, default=240)
    # parser.add_argument('--img-cropsize', type=int, default=240)
    parser.add_argument('--resolution', type=int, default=518)

    parser.add_argument('--batch_size', type=int, default=1)
    parser.add_argument('--vis', type=str2bool, choices=[True, False], default=True)
    parser.add_argument("--root-dir", type=str, default="./result_winclip")
    parser.add_argument("--vis_path", type=str, default="../test_result/winclip_visual")
    parser.add_argument("--load-memory", type=str2bool, default=True)
    parser.add_argument("--cal-pro", type=str2bool, default=False)

    parser.add_argument("--experiment_indx", type=int, default=0)  #
    parser.add_argument("--sigma", type=int, default=4, help="zero shot")

    # method related parameters
    parser.add_argument('--k-shot', type=int, default=0)

    args = parser.parse_args()

    return args


if __name__ == '__main__':

    args = get_args()
    kwargs = vars(args)
    preprocess, target_transform = get_transform(args.image_size)  # img_size

    test_dataloader, test_dataset_inst = get_dataloader_from_args(phase='test', trans=preprocess,
                                                                  target_trans=target_transform, **kwargs)
    device = args.device
    class_name = kwargs['class_name']
    vis_path = args.vis_path
    if not os.path.exists(vis_path):
        os.mkdir(vis_path)
    vis_path = os.path.join(vis_path, class_name + 'ump')
    if not os.path.exists(vis_path):
        os.mkdir(vis_path)

    model = Vanilla(args, device=device).to(device)

    content = ''
    logger.info(f'设置参数:\n{kwargs}\n')
    content += f'设置参数:\n{kwargs}\n'
    # logger.info(f'模型:\n{model}\n')

    results = defaultdict(list)
    start_time = time.time()
    img_paths, gt_paths, img_names = [], [], []
    for idx, items in enumerate(test_dataloader):
        img, gt, label, img_name, img_type, img_path, gt_path, gt_a = items
        img_paths.extend(list(img_path))
        gt_paths.extend(list(gt_path))
        img_names.extend(list(img_name))
        img = img.to(device)
        gt[gt > 0.5], gt[gt <= 0.5] = 1, 0
        gt_a[gt_a > 0.5], gt_a[gt_a <= 0.5] = 1, 0
        # print(f'gt_a{gt_a.shape}')  # 1 1 518 518
        if model.precision == 'fp16':
            img = img.half()
        scores_map_lst, class_map, tokens, text = model(img, class_name)

        stack_tensor = torch.stack(tokens)  # 4  1 1370 768
        # gt_a = F.interpolate(gt_a, size=(37, 37), mode='bilinear', align_corners=False)
        gt_a = gt_a.detach().cpu()
        stack_tensor = torch.mean(stack_tensor, dim=0, keepdim=False)  # 1 1370 768
        stack_tensor = stack_tensor[:, 1:, :]

        stack_tensor = stack_tensor / stack_tensor.norm(dim=-1, keepdim=True)
        text = text / text.norm(dim=-1, keepdim=True)
        text = text.detach().cpu()
        stack_tensor = stack_tensor.detach().cpu()
        stack_tensor = stack_tensor.squeeze().reshape(37,37,768)

        if label[0] == 1:
            print('aaaaaa')
            full_visualization_pipeline(stack_tensor, text.squeeze(), gt_a.squeeze(), gt_a.squeeze(), vis_path,
                                        idx, 'cosine', False)

        if isinstance(scores_map_lst, list):
            scores_map = torch.stack(scores_map_lst)  # (4,12,518,518)
            scores_map = scores_map.sum(dim=0)  # (12,518,518)
            class_map = class_map.detach().cpu()
            scores_map = scores_map.detach().cpu()
        elif isinstance(scores_map_lst, numpy.ndarray):
            class_map = class_map.tolist()
            scores_map = scores_map_lst

        results['imgs_masks'].append(gt)
        results['gt_sp'].extend(label.detach().cpu())
        results['pr_sp'].extend(class_map)  # 图片级
        scores_map = torch.stack(
            [torch.from_numpy(gaussian_filter(i, sigma=args.sigma)) for i in scores_map], dim=0)
        results['anomaly_maps'].append(scores_map)  # 像素级
    # end_time = time.time()
    # elapsed_time = end_time - start_time
    # logger.info(f"推理时间:{elapsed_time:.2f} seconds\n%s")
    # content += f"推理时间:{elapsed_time:.2f} seconds\n%s"
    # start_time = time.time()
    # # 指标汇总
    # table_ls = []
    # table = []
    # table.append(class_name)
    results['anomaly_maps'] = torch.cat(results['anomaly_maps']).detach().cpu()
    # image_auroc = image_level_metrics(results, "image-auroc")
    # image_ap = image_level_metrics(results, "image-ap")
    # pixel_auroc = pixel_level_metrics(results, "pixel-auroc")
    # pixel_aupro = pixel_level_metrics(results, "pixel-aupro")
    # table.append(str(np.round(pixel_auroc * 100, decimals=1)))
    # table.append(str(np.round(pixel_aupro * 100, decimals=1)))
    # table.append(str(np.round(image_auroc * 100, decimals=1)))
    # table.append(str(np.round(image_ap * 100, decimals=1)))
    # table_ls.append(table)
    # result = tabulate(table_ls, headers=['objects', 'pixel_auroc', 'pixel_aupro', 'image_auroc', 'image_ap'],
    #                   tablefmt="pipe")
    # end_time = time.time()
    # elapsed_time = end_time - start_time
    # logger.info(f"计算指标时间:{elapsed_time:.2f} seconds\n%s")
    # content += f"计算指标时间:{elapsed_time:.2f} seconds\n%s"
    # logger.info(f"指标\n%s{result}")
    # content += f"指标:\n{result}"
    if args.vis:
        save_dir = os.path.join(args.save_path, args.experiment_name)
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)
        file_path = os.path.join(save_dir, f'{class_name}_metric.txt')
        with open(file_path, 'w', encoding='utf-8') as file:
            file.write(content)
        visualizer(img_paths, results['anomaly_maps'], img_size=518, cls_name=img_names, save_path=save_dir,
                   cls_type=class_name,
                   gt_paths=gt_paths)
        logger.info("可视化完成")
