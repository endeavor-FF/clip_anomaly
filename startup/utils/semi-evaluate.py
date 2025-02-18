#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@File   : semi-evaluate.py
@Author : WangFeng
@Date   : 2025/2/13 23:59
@Desc   : 用于无监督学习的测试脚本
"""
import torch
import torch.nn.functional as F
import numpy as np
from loguru import logger
from sklearn.metrics import auc, roc_auc_score, average_precision_score, f1_score, precision_recall_curve, pairwise
import numpy as np
from skimage import measure
from startup.utils import image_level_metrics, pixel_level_metrics, cal_pro_score
from tabulate import tabulate
import time
from collections import defaultdict
from scipy.ndimage import gaussian_filter
from tqdm import tqdm
import argparse
import random
from sklearn.metrics import auc, roc_auc_score, average_precision_score
from visualization import visual_util, visualize_embeddings, visualize_embeddings_img


def get_similarity_map(sm, shape):
    # sm (B,1369,2)  shape 518
    side = int(sm.shape[1] ** 0.5)  # 37
    sm = sm.reshape(sm.shape[0], side, side, -1).permute(0, 3, 1, 2)  # reshape (B,37,37,2) premute (B,2,37,37)
    sm = torch.nn.functional.interpolate(sm, shape, mode='bilinear')  # (B,2,518,518)
    sm = sm.permute(0, 2, 3, 1)
    return sm  # (B,518,518,2)


def normalize(pred, max_value=None, min_value=None):
    if max_value is None or min_value is None:
        if (pred.max() - pred.min()) == 0:
            return np.zeros_like(pred)
        else:
            return (pred - pred.min()) / (pred.max() - pred.min())
    else:
        return (pred - min_value) / (max_value - min_value)


def evaluate(val_dataloader, model, device, save_path=None):
    model.eval()
    start_time = time.time()
    content = ''
    results = defaultdict(lambda: defaultdict(list))
    val_dataloader_tqdm = tqdm(val_dataloader)
    for idx, items in enumerate(val_dataloader_tqdm):
        img = items['img']
        gt = items['img_mask']
        img_name = items['cls_name']
        label = items['anomaly']
        path = items['img_path'][0]
        class_name = items['cls_name'][0]
        img = img.to(device)
        idx += 1
        gt[gt > 0.5], gt[gt <= 0.5] = 1, 0
        # print(f'gtgt:{gt.shape}')

        pair_feat_lst, post_pair_feat_lst, lst = model(img, img_name)
        # b 1370 1024           b 1370 1 768
        # visualize_embeddings(noise.detach().cpu().numpy(), normal.detach().cpu().numpy(), idx)
        # visualize_embeddings_img(path, noise.detach().cpu(), normal.detach().cpu(), idx)
        # new_feat, ori_feat = text_features
        # text_feature_expand = ori_feat.expand(ori_feat.shape[0], post_pair_feat_lst[0][0].shape[1],
        #                                       ori_feat.shape[2],
        #                                       ori_feat.shape[3])  # b 1370 2 768
        # sc_list_en = []
        # sc_list_de = []
        # for en, de in post_pair_feat_lst:
        #     anomaly_map_en = en * text_feature_expand  # b 1370 1 768  *  b 1370 2 768
        #     anomaly_map_de = de * text_feature_expand
        #     anomaly_map_en = anomaly_map_en.sum(-1)
        #     anomaly_map_de = anomaly_map_de.sum(-1)
        #     # anomaly_map_en = anomaly_map_en.softmax(-1)
        #     # anomaly_map_de = anomaly_map_de.softmax(-1)
        #
        #     anomaly_map_en = anomaly_map_en[:, 1:, :]  # b 1369 2
        #     anomaly_map_de = anomaly_map_de[:, 1:, :]  # b 1369 2
        #     anomaly_map_en = get_similarity_map(anomaly_map_en, 518)
        #     anomaly_map_de = get_similarity_map(anomaly_map_de, 518)
        #     anomaly_map_en = torch.softmax(anomaly_map_en, dim=-1)  # b h h 2
        #     anomaly_map_de = torch.softmax(anomaly_map_de, dim=-1)  # b h h 2
        #     sc_list_en.append(anomaly_map_en[:, :, :, 1].detach().cpu().numpy())
        #     sc_list_de.append(anomaly_map_de[:, :, :, 1].detach().cpu().numpy())
        # sc_map_en = np.stack(sc_list_en)
        # sc_map_de = np.stack(sc_list_de)
        #
        # sc_map_mean = np.mean(sc_map_en, axis=0, keepdims=False)
        # results[img_name[0]]['anomaly_maps1'].append(sc_map_mean)  # (b,518,518)
        # sc_map_mean = np.mean(sc_map_de, axis=0, keepdims=False)
        # results[img_name[0]]['anomaly_maps2'].append(sc_map_mean)  # (b,518,518)
        # #
        # if save_path is not None:
        #     visual_util(sc_map_en, path, gt.detach().cpu().numpy(), class_name + '_en', save_path)
        #     visual_util(sc_map_de, path, gt.detach().cpu().numpy(), class_name + '_de', save_path)

        # (b,1370,2,768)
        map_en_lst = []
        map_de_lst = []
        diffs = []
        for en_f, de_f in lst:
            side = int(en_f[:, 1:, :, :].shape[1] ** 0.5)
            b = en_f.shape[0]
            de_f = de_f.sum(-1)  # (b,1370,2)
            en_f = en_f.sum(-1)  # (b,1370,2)
            en_f = en_f.permute(0, 2, 1)[:, :, 1:].reshape(b, -1, side, side)
            de_f = de_f.permute(0, 2, 1)[:, :, 1:].reshape(b, -1, side, side)
            a_map_en = F.interpolate(en_f, size=518, mode='bilinear', align_corners=True)  # b 1 518 518
            a_map_de = F.interpolate(de_f, size=518, mode='bilinear', align_corners=True)
            anomaly_map_en = torch.softmax(a_map_en, dim=1)  # b 2 518 518
            anomaly_map_de = torch.softmax(a_map_de, dim=1)  # b 2 518 518
            diff = torch.softmax(a_map_en - a_map_de, dim=1)
            anomaly_map_en = anomaly_map_en[:, 1, :, :]
            anomaly_map_de = anomaly_map_de[:, 1, :, :]
            diffs.append(diff[:, 1, :, :].detach().cpu().numpy())
            map_en_lst.append(anomaly_map_en.detach().cpu().numpy())
            map_de_lst.append(anomaly_map_de.detach().cpu().numpy())
        map_en_lst_score = np.stack(map_en_lst)
        map_de_lst_score = np.stack(map_de_lst)
        diffs_score = np.stack(diffs)

        a_map_list = []
        for en_f, de_f in pair_feat_lst:
            side = int(en_f[:, 1:, :].shape[1] ** 0.5)
            b = en_f.shape[0]
            en_f = en_f.permute(0, 2, 1)[:, :, 1:].reshape(b, -1, side, side)
            de_f = de_f.permute(0, 2, 1)[:, :, 1:].reshape(b, -1, side, side)
            a_map = 1 - F.cosine_similarity(en_f, de_f)  #
            a_map = torch.unsqueeze(a_map, dim=1)
            a_map = F.interpolate(a_map, size=518, mode='bilinear', align_corners=True)
            a_map = a_map[:, 0, :, :].to('cpu').detach().numpy()  # (b,518,518)
            a_map_list.append(a_map)
        score_map = np.stack(a_map_list)  # (4,b,518,518)

        ll = []
        for x, y in zip(a_map_list, diffs):
            ll.append(np.maximum(x,y))
        score_map_ll = np.stack(ll)  # (4,b,518,518)


        a_map_list2 = []
        # en_f : (b 1370 768)
        for en_f, de_f in post_pair_feat_lst:
            side = int(en_f[:, 1:, :].shape[1] ** 0.5)
            b = en_f.shape[0]
            en_f = en_f.permute(0, 2, 1)[:, :, 1:].reshape(b, -1, side, side)
            de_f = de_f.permute(0, 2, 1)[:, :, 1:].reshape(b, -1, side, side)
            a_map = 1 - F.cosine_similarity(en_f, de_f)  #
            a_map = torch.unsqueeze(a_map, dim=1)
            a_map = F.interpolate(a_map, size=518, mode='bilinear', align_corners=True)
            a_map = a_map[:, 0, :, :].to('cpu').detach().numpy()  # (b,518,518)
            a_map_list2.append(a_map)
        score_map_1 = np.stack(a_map_list2)  # (4,b,518,518)

        score_map_mean = np.mean(score_map, axis=0, keepdims=False)
        results[img_name[0]]['anomaly_maps'].append(score_map_mean)  # (b,518,518)

        score_map_mean_1 = np.mean(score_map_1, axis=0, keepdims=False)
        results[img_name[0]]['anomaly_maps1'].append(score_map_mean_1)  # (b,518,518)

        score_map_mean_1 = np.mean(map_en_lst_score, axis=0, keepdims=False)
        results[img_name[0]]['anomaly_maps2'].append(score_map_mean_1)  # (b,518,518)

        score_map_mean_1 = np.mean(map_de_lst_score, axis=0, keepdims=False)
        results[img_name[0]]['anomaly_maps3'].append(score_map_mean_1)  # (b,518,518)

        score_map_mean_1 = np.mean(diffs_score, axis=0, keepdims=False)
        results[img_name[0]]['anomaly_maps4'].append(score_map_mean_1)  # (b,518,518)

        score_map_mean_1 = np.mean(score_map_ll, axis=0, keepdims=False)
        results[img_name[0]]['anomaly_maps5'].append(score_map_mean_1)  # (b,518,518)

        # print(f'map_de_lst_score:{map_de_lst_score[0].shape}')
        # print(f'map_de_lst_score:{map_de_lst_score[0].shape}')
        # print(f'score_map_1:{score_map_1[0].shape}')
        # print(f'score_map_1:{score_map_1[0].shape}')

        # if save_path is not None: visual_util(score_map, path, gt.detach().cpu().numpy(),
        #                                       class_name, save_path)
        # if save_path is not None: visual_util(score_map_1, path, gt.detach().cpu().numpy(),
        #                                       class_name + 'cos_map', save_path)
        # if save_path is not None: visual_util(map_en_lst_score, path, gt.detach().cpu().numpy(),
        #                                       class_name + 'en_map', save_path)
        # if save_path is not None: visual_util(map_de_lst_score, path, gt.detach().cpu().numpy(),
        #                                       class_name + 'de_map', save_path)
        if save_path is not None: visual_util(diffs_score, path, gt.detach().cpu().numpy(),
                                              class_name + 'diff_map', save_path)
        if save_path is not None: visual_util(score_map_ll, path, gt.detach().cpu().numpy(),
                                              class_name + 'max(diff_map,cos)', save_path)

        can_k = -2000
        pr_sp_2 = np.partition(score_map_mean.reshape(score_map_mean.shape[0], -1), kth=can_k)[:, can_k:]
        pr_sp_tmp = np.mean(pr_sp_2, axis=1)
        pr_sp = pr_sp_tmp

        results[img_name[0]]['imgs_masks'].append(gt)
        results[img_name[0]]['gt_sp'].extend(label.detach().cpu())
        results[img_name[0]]['pr_sp'].extend(pr_sp)  # 图片级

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
        table2 = []
        table.append(obj)
        table2.append(obj)

        results[obj]['anomaly_maps'] = np.concatenate(results[obj]['anomaly_maps'], axis=0)  # (b 518 518)
        results[obj]['anomaly_maps1'] = np.concatenate(results[obj]['anomaly_maps1'], axis=0)
        results[obj]['anomaly_maps2'] = np.concatenate(results[obj]['anomaly_maps2'], axis=0)
        results[obj]['anomaly_maps3'] = np.concatenate(results[obj]['anomaly_maps3'], axis=0)
        results[obj]['anomaly_maps4'] = np.concatenate(results[obj]['anomaly_maps4'], axis=0)
        results[obj]['anomaly_maps5'] = np.concatenate(results[obj]['anomaly_maps5'], axis=0)

        pr_sp_tmp = np.array(results[obj]['pr_sp'])
        pr_sp_tmp = (pr_sp_tmp - pr_sp_tmp.min()) / (pr_sp_tmp.max() - pr_sp_tmp.min())
        results[obj]['pr_sp'] = pr_sp_tmp

        # ------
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

        pr_cal = np.array(results[obj]['anomaly_maps1'])
        # pixel_auroc = roc_auc_score(gt_cal.ravel(), pr_cal.ravel())
        if len(gt_cal.shape) == 4:
            gt_cal = gt_cal.squeeze(1)
        if len(pr_cal.shape) == 4:
            pr_cal = pr_cal.squeeze(1)
        pro1 = 0

        pr_cal = np.array(results[obj]['anomaly_maps2'])
        # pixel_auroc = roc_auc_score(gt_cal.ravel(), pr_cal.ravel())
        if len(gt_cal.shape) == 4:
            gt_cal = gt_cal.squeeze(1)
        if len(pr_cal.shape) == 4:
            pr_cal = pr_cal.squeeze(1)
        pro2 = 0

        pr_cal = np.array(results[obj]['anomaly_maps3'])
        # pixel_auroc = roc_auc_score(gt_cal.ravel(), pr_cal.ravel())
        if len(gt_cal.shape) == 4:
            gt_cal = gt_cal.squeeze(1)
        if len(pr_cal.shape) == 4:
            pr_cal = pr_cal.squeeze(1)
        pro3 = 0

        pr_cal = np.array(results[obj]['anomaly_maps5'])
        # pixel_auroc = roc_auc_score(gt_cal.ravel(), pr_cal.ravel())
        if len(gt_cal.shape) == 4:
            gt_cal = gt_cal.squeeze(1)
        if len(pr_cal.shape) == 4:
            pr_cal = pr_cal.squeeze(1)
        pro4 = cal_pro_score(gt_cal, pr_cal)
        # ------
        # pr_cal = np.array(results[obj]['anomaly_maps1'])
        # pixel_auroc = roc_auc_score(gt_cal.ravel(), pr_cal.ravel())
        # if len(gt_cal.shape) == 4:
        #     gt_cal = gt_cal.squeeze(1)
        # if len(pr_cal.shape) == 4:
        #     pr_cal = pr_cal.squeeze(1)
        # ------

        # ------
        gt_sp_cal = np.array(results[obj]['gt_sp'])
        pr_sp_cal = np.array(results[obj]['pr_sp'])

        image_auroc = roc_auc_score(gt_sp_cal, pr_sp_cal)
        image_ap = average_precision_score(gt_sp_cal, pr_sp_cal)

        # ------

        table.append(str(np.round(pixel_auroc * 100, decimals=1)))
        table.append(str(np.round(pro * 100, decimals=1)))
        table.append(str(np.round(image_auroc * 100, decimals=1)))
        table.append(str(np.round(image_ap * 100, decimals=1)))
        table.append(str(np.round(pro1 * 100, decimals=1)))
        table.append(str(np.round(pro2 * 100, decimals=1)))
        table.append(str(np.round(pro3 * 100, decimals=1)))
        table.append(str(np.round(pro4 * 100, decimals=1)))

        pixel_auroc_lst.append(pixel_auroc * 100)
        pixel_aupro_lst.append(pro * 100)
        image_ap_lst.append(image_ap * 100)
        image_auroc_lst.append(image_auroc * 100)

        table_ls.append(table)
        # table_ls_2.append(table2)

    table_ls.append(['mean', str(np.round(np.mean(pixel_auroc_lst), decimals=1)),
                     str(np.round(np.mean(pixel_aupro_lst), decimals=1)),
                     str(np.round(np.mean(image_auroc_lst), decimals=1)),
                     str(np.round(np.mean(image_ap_lst), decimals=1)), '', '', '', ''])
    result = tabulate(table_ls,
                      headers=['objects', 'pixel_auroc', 'pixel_aupro', 'image_auroc', 'image_ap', 'pro1', 'pro2',
                               'pro3', 'pro4'],
                      tablefmt="pipe")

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
                        default='/Users/fengfeng/Desktop/ClipVision/repair/8_head/cable_epoch_20.pth')  #

    parser.add_argument("--sigma", type=int, default=4, help="zero shot")
    parser.add_argument("--val_datasets_name", type=str, default='mvtec', help="zero shot")
    parser.add_argument("--val_datasets_path", type=str, default='/Users/fengfeng/Desktop/new_mvtec',
                        help="zero shot")
    parser.add_argument("--vis_path", type=str, default='/Users/fengfeng/Desktop/new_mvtec',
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
    from startup.ad_clip import CLIPVision, CLIPVisionWithRepair, CLIPDistill4AD
    from startup.utils import MVTecDataset, VisaDataset
    import torchvision.transforms as transforms

    setup_seed(444)
    args = get_args()
    image_size = 518
    model = CLIPDistill4AD(args)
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
                               mode='test', train_data='test', product_list=['cable'])
    val_dataloader = torch.utils.data.DataLoader(val_dataset, batch_size=1, shuffle=False)
    checkpoint = torch.load(args.ckp_path, map_location=device)
    # model.prompt_learner.load_state_dict(checkpoint['prompt_learner'])
    model.linear_fusion.load_state_dict(checkpoint['linear_fusion'])
    model.decoder.load_state_dict(checkpoint['decoder'])
    model.text_Adapter.load_state_dict(checkpoint['text_Adapter'])
    evaluate(val_dataloader, model, device, args.vis_path)
