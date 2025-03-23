#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@File   : bimodal-evaluate.py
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


def get_scores(en_f, text_feature):
    side = int(en_f.shape[1] ** 0.5)
    b = en_f.shape[0]
    en_f_map = text_feature * en_f.unsqueeze(dim=2)  # b 1 2 768 * b 1369 1 768
    en_f_map = en_f_map.sum(-1)  # b 1369 2 768
    # en_f_map = en_f_map.softmax(dim=-1)
    en_f_map = en_f_map.permute(0, 2, 1).reshape(b, -1, side, side)
    a_map_en = F.interpolate(en_f_map, size=518, mode='bilinear')  # b 2 518 518
    a_map_en = torch.softmax(a_map_en, dim=1)
    a_map_en = a_map_en[:, 1, :, :]  # b 518 518
    return a_map_en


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


def compute_similarity(image_features, text_features, t=2):
    '''

     image_features b 1370 768
     text_features b 2 768
    -------
    # eat:torch.Size([14, 785, 1024])
                # text_feats:torch.Size([1, 2, 1024])

    '''
    prob_1 = image_features[:, :1, :] @ text_features.permute(0, 2, 1)  # (B,1,768) @ (b,768,2) -> b 1 2
    b, n_t, n_i, c = image_features.shape[0], text_features.shape[1], image_features.shape[1], image_features.shape[
        2]
    # print(f'b, n_t, n_i, c:{b, n_t, n_i, c}')  # 14 2 785 1024
    text_features = text_features.unsqueeze(dim=0)
    text_features = text_features.expand(b, 1, n_t, c)
    feats = image_features.reshape(b, n_i, 1, c) * text_features  # 哈达玛积
    # 14 785 1 1024    14 1 2 1024
    similarity = feats.sum(-1)  # (B,1370,2)
    # print(f'similarity:{similarity.shape}') # similarity:torch.Size([b, 1370, 2])
    return (similarity / 0.07).softmax(-1), prob_1  # (B,1370,2) (B,1,2)


from PIL import Image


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
        norml_img = items['normal_img']
        label = items['anomaly']
        path = items['img_path'][0]
        class_name = items['cls_name'][0]
        if class_name == 'cable':
            continue
        img = img.to(device)
        norml_img = norml_img.to(device)
        idx += 1
        gt[gt > 0.5], gt[gt <= 0.5] = 1, 0
        img = Image.open('/Users/fengfeng/Desktop/VisA_20220922/cashew/Data/Images/Normal/118.JPG')
        img = train_preprocess(img)
        img = img.unsqueeze(0)
        new_final_inference_lst, text_feat_cls, new_final_reference_lst = model(img, norml_img)

        cos_sim = F.cosine_similarity(text_feat_cls[:, 0, :], text_feat_cls[:, 1, :], dim=1)
        # print(f'epoch:{epoch}cos_sim:{cos_sim.sum()}')
        # new_final :bs 577(1+576) 768
        # text_feat_cls:3 2 768
        # new_final_reference:bs 577(1+576) 768
        # bs 7 1024

        new_final_inference_ = new_final_inference_lst[-1][:, 1:, :]  # bs 576 768
        new_final_inference_ = new_final_inference_ / new_final_inference_.norm(dim=-1, keepdim=True)

        new_final_reference = new_final_reference_lst[-1][:, 1:, :]  # bs 576 768
        new_final_reference = new_final_reference / new_final_reference.norm(dim=-1, keepdim=True)

        side = int(new_final_reference.shape[1] ** 0.5)
        visual_map = new_final_inference_ * new_final_reference  # bs 576 768

        similarity_sum = visual_map.sum(dim=-1, keepdim=True)  # (bs, 576, 1)
        similarity_sum = similarity_sum.permute(0, 2, 1).view(similarity_sum.shape[0], -1, side, side)
        similarity_sum = torch.nn.functional.interpolate(similarity_sum, image_size, mode='bilinear').permute(0, 2,
                                                                                                              3,
                                                                                                              1)
        similarity_sum = similarity_sum.squeeze(-1).view(similarity_sum.shape[0], -1)  # (bs, 576)
        similarity_prob = torch.sigmoid(similarity_sum)
        similarity_prob = 1 - similarity_prob
        visual_map = similarity_prob.view(similarity_prob.shape[0], image_size, image_size)

        text_feat_cls = text_feat_cls.unsqueeze(1)  # bs 1 2 768

        text_feat_cls = text_feat_cls / text_feat_cls.norm(dim=-1, keepdim=True)

        multimodal_map_lst = []
        for new_final_inference in new_final_inference_lst:
            new_final_inference = new_final_inference[:, 1:, :]  # bs 576 768
            new_final_inference = new_final_inference / new_final_inference.norm(dim=-1, keepdim=True)
            new_final_inference_trans = new_final_inference.unsqueeze(2)  # bs 576 1 768
            multimodal_map = new_final_inference_trans * text_feat_cls  # bs 576 2 768
            multimodal_map = multimodal_map.sum(-1)
            multimodal_map = (multimodal_map / 0.07).softmax(-1)  # bs 576 2
            multimodal_map = multimodal_map.permute(0, 2, 1).view(multimodal_map.shape[0], -1, side, side)
            multimodal_map_numpy = multimodal_map.detach().cpu().numpy()
            multimodal_map = torch.nn.functional.interpolate(multimodal_map, image_size, mode='bilinear')
            multimodal_map = torch.softmax(multimodal_map, dim=1)
            multimodal_map_lst.append(multimodal_map)
        continue
        # score_map_mean = np.mean(score_map_en, axis=0, keepdims=False)
        # results[img_name[0]]['anomaly_maps1'].append(score_map_mean)  # (b,518,518)
        #
        # score_map_mean = np.mean(score_map_de, axis=0, keepdims=False)
        # results[img_name[0]]['anomaly_maps2'].append(score_map_mean)  # (b,518,518)

        # if save_path is not None: visual_util(score_map, path, gt.detach().cpu().numpy(), class_name + '_ori',
        #                                       save_path)
        # if save_path is not None: visual_util(score_map_en, path, gt.detach().cpu().numpy(), class_name + '_en',
        #                                       save_path)
        # if save_path is not None: visual_util(score_map_de, path, gt.detach().cpu().numpy(), class_name + '_de',
        #                                       save_path)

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
        results[obj]['anomaly_maps1'] = np.concatenate(results[obj]['anomaly_maps1'], axis=0)  # (b 518 518)
        # results[obj]['anomaly_maps2'] = np.concatenate(results[obj]['anomaly_maps2'], axis=0)  # (b 518 518)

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
        pro = 1
        # pro = cal_pro_score(gt_cal, pr_cal)
        # ------

        pr_cal = np.array(results[obj]['anomaly_maps1'])

        if len(gt_cal.shape) == 4:
            gt_cal = gt_cal.squeeze(1)
        if len(pr_cal.shape) == 4:
            pr_cal = pr_cal.squeeze(1)
        # pro1 = cal_pro_score(gt_cal, pr_cal)
        pro1 = 1

        # pixel_auroc = roc_auc_score(gt_cal.ravel(), pr_cal.ravel())
        # if len(gt_cal.shape) == 4:
        #     gt_cal = gt_cal.squeeze(1)
        # if len(pr_cal.shape) == 4:
        #     pr_cal = pr_cal.squeeze(1)
        # pro2 = cal_pro_score(gt_cal, pr_cal)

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
        # table.append(str(np.round(pro2 * 100, decimals=1)))

        pixel_auroc_lst.append(pixel_auroc * 100)
        pixel_aupro_lst.append(pro * 100)
        image_ap_lst.append(image_ap * 100)
        image_auroc_lst.append(image_auroc * 100)

        table_ls.append(table)
        # table_ls_2.append(table2)

    table_ls.append(['mean', str(np.round(np.mean(pixel_auroc_lst), decimals=1)),
                     str(np.round(np.mean(pixel_aupro_lst), decimals=1)),
                     str(np.round(np.mean(image_auroc_lst), decimals=1)),
                     str(np.round(np.mean(image_ap_lst), decimals=1))])
    result = tabulate(table_ls,
                      headers=['objects', 'pixel_auroc', 'pixel_aupro', 'image_auroc', 'image_ap', 'pro1'],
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
                        default='/Users/fengfeng/Desktop/ClipVision/repair/8_head/cable_epoch_40.pth')  #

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
    from startup.ad_clip import CLIPVision, CLIPVisionWithRepair, CLIPDistill4AD, CLIP4Repair, BiModalCLIP
    from startup.utils import MVTecDataset, VisaDataset
    import torchvision.transforms as transforms

    setup_seed(444)
    args = get_args()
    image_size = 334
    device = torch.device("cuda:{}".format(args.device_id) if torch.cuda.is_available() else "cpu")
    model = BiModalCLIP(device)

    print(f'device:{device}')
    model.to(device)
    train_preprocess = model.get_trans()
    target_trans = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.CenterCrop(image_size),
        transforms.ToTensor()
    ])
    args.val_datasets_path = '/Users/fengfeng/Desktop/new_mvtec'
    val_dataset = MVTecDataset(args.val_datasets_path, transform=train_preprocess, target_transform=target_trans,
                               mode='test', train_data='test', product_list=['screw'])
    val_dataloader = torch.utils.data.DataLoader(val_dataset, batch_size=1, shuffle=False)
    args.ckp_path = '/Users/fengfeng/Desktop/anomalyclip_ckp/epoch_5.pth'
    checkpoint = torch.load(args.ckp_path, map_location=device)
    model.prompt_learner.load_state_dict(checkpoint['prompt_learner'])
    # model.repair_module.load_state_dict(checkpoint['repair_module'])
    # model.fusion_module.load_state_dict(checkpoint['fusion_module'])
    evaluate(val_dataloader, model, device, args.vis_path)
