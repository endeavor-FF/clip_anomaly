#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@File   : evaluate.py
@Author : WangFeng
@Date   : 2025/2/9 16:23
@Desc   : 
"""
import torch
import torch.nn.functional as F
import numpy as np
from loguru import logger
from startup.utils import image_level_metrics, pixel_level_metrics, cal_pro_score
from tabulate import tabulate
import time
from collections import defaultdict
from scipy.ndimage import gaussian_filter
from tqdm import tqdm
import argparse
import random
from sklearn.metrics import auc, roc_auc_score, average_precision_score


def normalize(pred, max_value=None, min_value=None):
    if max_value is None or min_value is None:
        if (pred.max() - pred.min()) == 0:
            return np.zeros_like(pred)
        else:
            return (pred - pred.min()) / (pred.max() - pred.min())
    else:
        return (pred - min_value) / (max_value - min_value)


def evaluate(val_dataloader, model, device):
    model.eval()
    start_time = time.time()
    content = ''
    results = defaultdict(lambda: defaultdict(list))
    val_dataloader_tqdm = tqdm(val_dataloader)
    can_k = -2000
    for idx, items in enumerate(val_dataloader_tqdm):
        img = items['img']
        gt = items['img_mask']
        img_name = items['cls_name']
        label = items['anomaly']
        path = items['img_path']
        img = img.to(device)
        idx += 1
        scores_map_lst, class_map, diff_scores = model(img, img_name)
        if isinstance(scores_map_lst, list):
            scores_map = torch.stack(scores_map_lst)  # (4,12,518,518)
            if len(scores_map.shape) == 5:
                # 4,b,2,518,518
                scores_map = scores_map[:, :, 1, :, :]
                # 4 b 518 518
            scores_map_mean = torch.mean(scores_map, dim=0, keepdim=False)
            scores_map = scores_map.sum(dim=0)  # (b,518,518)
            class_map = class_map.detach().cpu()
            scores_map = scores_map.detach().cpu()
            scores_map = torch.stack(
                [torch.from_numpy(gaussian_filter(i, sigma=4)) for i in scores_map], dim=0)
            results[img_name[0]]['anomaly_maps'].append(scores_map)  # 像素级
            scores_map_mean = scores_map_mean.detach().cpu()
            pr_sp_2 = np.partition(scores_map_mean.reshape(scores_map_mean.shape[0], -1), kth=can_k)[:, can_k:]
            pr_sp_tmp = np.mean(pr_sp_2, axis=1)
            pr_sp = pr_sp_tmp
            results[img_name[0]]['pr_sp'].extend(pr_sp)  # 图片级

        gt[gt > 0.5], gt[gt <= 0.5] = 1, 0
        results[img_name[0]]['imgs_masks'].append(gt)
        results[img_name[0]]['gt_sp'].extend(label.detach().cpu())
        results[img_name[0]]['pr_sp1'].extend(class_map)  # 图片级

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
    header = ['objects']
    for obj in obj_list:
        table = []
        table2 = []
        table.append(obj)
        table2.append(obj)

        results[obj]['anomaly_maps'] = torch.cat(results[obj]['anomaly_maps']).detach().cpu()

        pr_sp_tmp = np.array(results[obj]['pr_sp'])
        pr_sp_tmp = (pr_sp_tmp - pr_sp_tmp.min()) / (pr_sp_tmp.max() - pr_sp_tmp.min())
        results[obj]['pr_sp'] = pr_sp_tmp

        # ------
        # pixel
        gt_cal = results[obj]['imgs_masks']
        gt_cal = np.concatenate([tensor.squeeze(dim=1).numpy() for tensor in gt_cal], axis=0)
        pr_cal = np.array(results[obj]['anomaly_maps'])
        pixel_auroc = roc_auc_score(gt_cal.ravel(), pr_cal.ravel())
        if len(gt_cal.shape) == 4:
            gt_cal = gt_cal.squeeze(1)
        if len(pr_cal.shape) == 4:
            pr_cal = pr_cal.squeeze(1)
        pro = cal_pro_score(gt_cal, pr_cal)
        # ------

        # ------
        # image
        gt_sp_cal = np.array(results[obj]['gt_sp'])
        pr_sp_cal = np.array(results[obj]['pr_sp'])

        image_auroc = roc_auc_score(gt_sp_cal, pr_sp_cal)
        image_ap = average_precision_score(gt_sp_cal, pr_sp_cal)

        # ------

        table.append(str(np.round(pixel_auroc * 100, decimals=1)))
        header.append('pixel_auroc')
        table.append(str(np.round(pro * 100, decimals=1)))
        header.append('pixel_aupro')
        table.append(str(np.round(image_auroc * 100, decimals=1)))
        header.append('image_auroc')
        table.append(str(np.round(image_ap * 100, decimals=1)))
        header.append('image_ap')

        pixel_auroc_lst.append(pixel_auroc * 100)
        pixel_aupro_lst.append(pro * 100)
        image_auroc_lst.append(image_auroc * 100)
        image_ap_lst.append(image_ap * 100)

        table_ls.append(table)

    table_ls.append(['mean',
                     str(np.round(np.mean(pixel_auroc_lst), decimals=1)),
                     str(np.round(np.mean(pixel_aupro_lst), decimals=1)),
                     str(np.round(np.mean(image_auroc_lst), decimals=1)),
                     str(np.round(np.mean(image_ap_lst), decimals=1))])
    result = tabulate(table_ls, headers=header, tablefmt="pipe")

    end_time = time.time()
    elapsed_time = end_time - start_time
    logger.info(f"计算指标时间:{elapsed_time:.2f} seconds\n%s")
    content += f"计算指标时间:{elapsed_time:.2f} seconds\n%s"
    logger.info(f"指标\n%s{result}")
    content += f"指标:\n{result}"
    return np.mean(pixel_auroc_lst), np.mean(pixel_aupro_lst), np.mean(image_ap_lst), np.mean(image_auroc_lst), content


def get_args():
    parser = argparse.ArgumentParser(description='Anomaly detection test')
    # parser.add_argument('--train_dataset', type=str, default='mvtec', choices=['mvtec', 'visa'])
    # parser.add_argument('--class-name', type=str, default='bottle')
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
        "--device", type=str, default="cuda", help="running on cpu only!, default=False"
    )
    parser.add_argument("--image_size", type=int, default=518, help="image size")
    parser.add_argument("--device_id", type=int, default=0, help="image size")
    # parser.add_argument('--save_path', type=str, default='../train_result')  #
    parser.add_argument('--ckp_path', type=str,
                        default='/Users/fengfeng/Desktop/ClipVision/repair/212-cos/epoch_8.pth')  #

    # parser.add_argument('--learning_rate', type=float, default=0.01)

    # parser.add_argument('--batch_size', type=int, default=1)
    # parser.add_argument('--save_freq', type=int, default=14)
    # parser.add_argument("--epochs", type=int, default=15)  #
    parser.add_argument("--sigma", type=int, default=4, help="zero shot")
    parser.add_argument("--val_datasets_name", type=str, default='mvtec', help="zero shot")
    # parser.add_argument("--train_datasets_name", type=str, default='mvtec', help="zero shot")
    # parser.add_argument("--train_datasets_path", type=str, default='/root/autodl-tmp/Mvtec', help="zero shot")
    # parser.add_argument("--experiment_name", type=str, default='baseline', help="zero shot")
    parser.add_argument("--val_datasets_path", type=str, default='/Users/fengfeng/Desktop/new_mvtec',
                        help="zero shot")

    args = parser.parse_args()

    return args


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


if __name__ == '__main__':
    from startup.ad_clip import CLIPVision, CLIPVisionWithRepair
    from startup.utils import MVTecDataset, VisaDataset
    import torchvision.transforms as transforms

    setup_seed(444)
    args = get_args()
    image_size = 518
    model = CLIPVisionWithRepair(args)
    device = torch.device("cuda:{}".format(args.device_id) if torch.cuda.is_available() else "cpu")
    print(f'device:{device}')
    model.to(device)
    train_preprocess, val_preprocess = model.get_transform()
    target_trans = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.CenterCrop(image_size),
        transforms.ToTensor()
    ])
    val_dataset = MVTecDataset(args.val_datasets_path, transform=val_preprocess, target_transform=target_trans,
                               mode='test', product_list=['bottle'])
    val_dataloader = torch.utils.data.DataLoader(val_dataset, batch_size=1, shuffle=False)
    # checkpoint = torch.load(args.ckp_path, map_location=device)
    # model.prompt_learner.load_state_dict(checkpoint['prompt_learner'])
    # model.repair_learner.load_state_dict(checkpoint['repair_learner'])
    evaluate(val_dataloader, model, device)
