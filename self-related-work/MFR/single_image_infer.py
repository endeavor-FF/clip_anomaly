import os
import cv2
import json
import torch
import random
import logging
import argparse
import numpy as np
from tabulate import tabulate
import torch.nn.functional as F
import torchvision.transforms as transforms
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve
from utils.dataset import VisaDataset, MVTecDataset, OtherDataset
from models.prompt_ensemble import Prompt_Ensemble
from tqdm import tqdm
from models.pre import Context_Prompting
from models.post import Zero_Parameter
from models.model_CLIP import Load_CLIP, tokenize
from tqdm import tqdm
from torch import nn
from scipy.ndimage import gaussian_filter
from utils.tools import cal_iou, normalize, visualization, cal_pro_score, auc
from PIL import Image
import torchvision.transforms as transforms
class LinearLayer(nn.Module):
    def __init__(self, dim_in, dim_out, k, model):
        super(LinearLayer, self).__init__()
        assert 'ViT' in model
        self.fc = nn.ModuleList([nn.Linear(dim_in, dim_out) for i in range(k)])
    def forward(self, tokens):
        tokens_list = []
        for i in range(len(tokens)):
            tokens_list.append(self.fc[i](tokens[i][:, 1:, :]))
        return tokens_list

def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def _load_stages(model, params, exclude_key=None):
    for n, m in model.named_parameters():
        if exclude_key and exclude_key in n:
            assert m.data.size() == params[n].data.size()
            m.data = params[n].data


def single_image_test(img_path):
    img_size = 518
    features_list = [6,12,18,24]
    prompt_len = 2
    depp_prompt_len = 1
    total_d_layer_len = 11
    use_global = True
    save_path = './test_single/'
    checkpoint_path = '/root/autodl-tmp/mm/clip_anomaly/self-related-work/VCP/my_exps/train_visa_123/epoch_14_group_id_2.pth'
    config_path = '/root/autodl-tmp/mm/clip_anomaly/self-related-work/MFR/models/model_configs/ViT-L-14-336.json'
    pretrained_path = '/root/autodl-tmp/mm/pretrain/ViT-L-14-336px.pt'
    mode_model = 'ViT-L-14-336'



    if not os.path.exists(save_path):
        os.makedirs(save_path)
    device = torch.device("cuda:{}".format(0) if torch.cuda.is_available() else "cpu")

    # clip
    model , preprocess_train , preprocess_test = Load_CLIP(img_size, pretrained_path, device=device, deep_prompt_len = depp_prompt_len, total_d_layer_len = total_d_layer_len)
    model.to(device)
    model.eval()

    tokenizer = tokenize


    # seg
    with open(config_path, 'r') as f:
        model_configs = json.load(f)


    linearlayer = LinearLayer(model_configs['vision_cfg']['width'], model_configs['embed_dim'],
                              len(features_list), mode_model).to(device)
    linearlayer.eval()

    New_Lan_Embed = Context_Prompting(model_configs, cla_len= prompt_len).to(device)
    New_Lan_Embed.eval()
    prompt_ceshi = Prompt_Ensemble( prompt_len,tokenizer)


    Zero_try = Zero_Parameter(dim_v = model_configs["vision_cfg"]['width'], dim_t =  model_configs['text_cfg']['width'], dim_out= model_configs["vision_cfg"]['width']).to(device)
    Zero_try.eval()

    checkpoint = torch.load(checkpoint_path, map_location= device)
    linearlayer.load_state_dict(checkpoint["trainable_linearlayer"], strict=False)
    New_Lan_Embed.load_state_dict(checkpoint["New_Lan_Embed"])
    Zero_try.load_state_dict(checkpoint["Zero_try"], strict=False)
    _load_stages(model, checkpoint, "prompt")
    print('模型加载完成')

    # dataset
    transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.CenterCrop(img_size),
            transforms.ToTensor()
    ])
    image = Image.open(img_path)
    image = preprocess_test(image)
    image = image.unsqueeze(0)
    image = image.to(device).half()
    print(f'加载image{image.shape}')

    with torch.no_grad(), torch.cuda.amp.autocast():
        image_features, patch_tokens = model.encode_image(image, features_list)
        class_token = New_Lan_Embed.before_extract_feat(patch_tokens,image_features.clone(), use_global = use_global)
        text_embeddings = prompt_ceshi.forward_ensemble(model, class_token, device)
        text_embeddings = text_embeddings.permute(0,2,1)
        anomaly_maps_new = []
        for layer in range(len(patch_tokens)):
            dense_feature = patch_tokens[layer][:,1:,:].clone()
            dense_feature = dense_feature /  dense_feature.norm(dim=-1, keepdim = True)
            F_s_a, F_t_a = Zero_try(text_embeddings.permute(0,2,1), dense_feature)
            anomaly_map_new = (Zero_try.prompt_temp_l1.exp() * dense_feature @ F_t_a.permute(0,2,1))
            B, L, C = anomaly_map_new.shape
            H = int(np.sqrt(L))
            anomaly_map_new = F.interpolate(anomaly_map_new.permute(0, 2, 1).view(B,2,H,H),
                                        size = img_size, mode = 'bilinear', align_corners=True)
            anomaly_map_new = torch.softmax(anomaly_map_new, dim =1)[:, 1, :, :]
            anomaly_maps_new.append(anomaly_map_new.cpu().numpy())
        patch_tokens_linear = linearlayer(patch_tokens)
        anomaly_maps_raw = []
        for idx,layer in enumerate(range(len(patch_tokens_linear))):
            dense_feature = patch_tokens_linear[layer].clone()
            dense_feature = dense_feature /  dense_feature.norm(dim=-1, keepdim = True)
            anomaly_map_raw = (New_Lan_Embed.prompt_temp.exp() * dense_feature @ text_embeddings)
            B, L, C = anomaly_map_raw.shape
            H = int(np.sqrt(L))
            anomaly_map_raw = F.interpolate(anomaly_map_raw.permute(0, 2, 1).view(B,2,H,H),
                                        size = img_size, mode = 'bilinear', align_corners=True)
            
            anomaly_map_raw = torch.softmax(anomaly_map_raw, dim =1)[:, 1, :, :]
            print(f'anomaly_map_raw:{anomaly_map_raw.shape}')#[32, 518, 518]
            print(f'B:{B}\n')
            if B == 1:
                anomaly_map_raw_ = anomaly_map_raw.detach().clone()
                anomaly_map_raw_ = anomaly_map_raw_.squeeze(0)
                anomaly_map_raw_ = anomaly_map_raw_.cpu().numpy()
                min_val = np.min(anomaly_map_raw_)
                max_val = np.max(anomaly_map_raw_)
                normalized_vector = (anomaly_map_raw_ - min_val) / (max_val - min_val) * 255
                normalized_vector = normalized_vector.astype(np.uint8)
                heatmap = cv2.applyColorMap(normalized_vector, cv2.COLORMAP_JET) 
                heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
                name = 'test'
                print(img_path)
                vis_img = cv2.resize(cv2.imread(img_path), (518, 518))
                vis_img = cv2.cvtColor(vis_img , cv2.COLOR_BGR2RGB)
                vis_img_1 = np.asarray(vis_img, dtype=float)
                visz_map = (0.4 * vis_img_1 + (1 - 0.4) * heatmap).astype(np.uint8)
                visz_map = cv2.cvtColor(visz_map , cv2.COLOR_BGR2RGB)
                png_path = os.path.join(save_path, f'{name}.png')
                png_path_raw = os.path.join(save_path, f'{name}_raw.png')
                png_path_gt = os.path.join(save_path, f'{name}_gt.png')
                # gt_mask = gt_mask.detach().clone()
                # gt_mask = gt_mask.squeeze(0).cpu().numpy()
                # print(f'gt_mask:{gt_mask.shape}')
                cv2.imwrite(png_path,visz_map)
                cv2.imwrite(png_path_raw,vis_img)
                print(f'保存位置:{png_path}\n')
            
        #     anomaly_maps_raw.append(anomaly_map_raw.cpu().numpy())
        # anomaly_map_raw = np.mean(anomaly_maps_raw, axis=0)
        # anomaly_map_new = np.mean(anomaly_maps_new, axis=0)
        # results['anomaly_map_raw'].append(anomaly_map_raw)
        # results['anomaly_map_new'].append(anomaly_map_new)
        # path = items['img_path']
        # results['path'].extend(path)
    print('calcuate_metric调用')
    # calcuate_metric(results, obj_list, logger ,alpha = 0.2, args = args)

def calcuate_metric(results, obj_list, logger, alpha = 0.2, args = None):

    table_ls = []
    auroc_sp_ls = []
    auroc_px_ls = []
    f1_sp_ls = []
    f1_px_ls = []
    aupro_px_ls = []
    aupro_sp_ls = []
    ap_sp_ls = []
    ap_px_ls = []
    iou_list = []
    iou_list_ls = []
    table_best_the = []

    names_list = np.array(results['cls_names'])
    gts_img = torch.tensor(results['gt_sp']).cpu().numpy()
    imgs_path = np.array(results['path'])

    anomaly_maps_raw = np.concatenate(results['anomaly_map_raw'], axis=0)
    anomaly_maps_new = np.concatenate(results['anomaly_map_new'], axis=0)
    gts_pixel = np.concatenate(results['imgs_masks'], axis=0)

    for obj in obj_list:
        table = []
        table.append(obj)
        can_k = -2000

        object_index = np.where(names_list == obj)[0]
        img_path_list = imgs_path[object_index]
        pr_px_1 = anomaly_maps_raw[object_index,:,:].copy()
        pr_px_2 = anomaly_maps_new[object_index,:,:].copy()
        gt_sp = gts_img[object_index].copy()
        gt_px = gts_pixel[object_index,:,:].copy()
        pr_px =  normalize(gaussian_filter(alpha * pr_px_1 + (1 - alpha) * pr_px_2, sigma=8,axes=(1,2)))
        pr_sp_1 = np.partition(pr_px_1.reshape(pr_px_1.shape[0],-1), kth=can_k)[:, can_k:]
        pr_sp_2 = np.partition(pr_px_2.reshape(pr_px_2.shape[0],-1), kth=can_k)[:, can_k:]

        pr_sp_tmp = np.mean(pr_sp_1, axis=1) + np.mean(pr_sp_2, axis=1)
        #pr_sp_tmp = np.max(pr_px, axis=(1,2))
        pr_sp_tmp = (pr_sp_tmp - pr_sp_tmp.min()) / (pr_sp_tmp.max() - pr_sp_tmp.min())
        pr_sp = pr_sp_tmp
        auroc_px = roc_auc_score(gt_px.ravel(), pr_px.ravel())    # pixel-level AUROC
        auroc_sp = roc_auc_score(gt_sp, pr_sp)  # image-level AUROC
        ap_sp = average_precision_score(gt_sp, pr_sp)  # image-level AP
        ap_px = average_precision_score(gt_px.ravel(), pr_px.ravel())  # pixel-level AP

        # f1_sp
        precisions, recalls, thresholds = precision_recall_curve(gt_sp, pr_sp)
        f1_scores = (2 * precisions * recalls) / (precisions + recalls)
        f1_sp = np.max(f1_scores[np.isfinite(f1_scores)])  # image-level F1-max

        # aupr
        #aupro_sp = auc(recalls, precisions)  # image-level PRO
        aupro_sp = 0

        # f1_px
        precisions, recalls, thresholds = precision_recall_curve(gt_px.ravel(), pr_px.ravel())
        f1_scores = (2 * precisions * recalls) / (precisions + recalls+ 1e-8)
        best_threshold = thresholds[np.argmax(f1_scores)]
        f1_px = np.max(f1_scores[np.isfinite(f1_scores)])   # pixel-level F1-max
        iou = cal_iou(gt_px.ravel(), (pr_px.ravel()>best_threshold))  # mIoU
        iou_list.append(iou)
        print("{}--->  iou:{}   f1-max:{}  threshold:{}".format(obj,iou,f1_px,best_threshold))

        # aupro
        if len(gt_px.shape) == 4:
            gt_px = gt_px.squeeze(1)
        if len(pr_px.shape) == 4:
            pr_px = pr_px.squeeze(1)
        aupro_px = cal_pro_score(gt_px, pr_px) # pixel-level AUPRO
        #aupro_px = 0


        #----------------------------------start visualization --------------------------#
        print("visualization {}".format(obj))

        for i in range(len(img_path_list)):
            cls = img_path_list[i].split('/')[-2]
            filename = img_path_list[i].split('/')[-1]
            save_vis = os.path.join(args.save_path, 'imgs', obj, cls)
            vis_img = vis_img = cv2.resize(cv2.imread(img_path_list[i]), (args.image_size, args.image_size))
            visualization(save_root= save_vis, pic_name=filename, raw_image= vis_img, raw_anomaly_map= np.squeeze(pr_px[i]), raw_gt= np.squeeze(gt_px[i]), the = best_threshold)
        #----------------------------------end visualization --------------------------#

        table.append(str(np.round(auroc_px * 100, decimals=2)))
        table.append(str(np.round(aupro_px * 100, decimals=2)))
        table.append(str(np.round(ap_px * 100, decimals=2)))

        table.append(str(np.round(f1_px * 100, decimals=2)))
        table.append(str(np.round(iou * 100, decimals=2)))


        table.append(str(np.round(auroc_sp * 100, decimals=2)))
        table.append(str(np.round(aupro_sp * 100, decimals=2)))

        table.append(str(np.round(ap_sp * 100, decimals=2)))
        table.append(str(np.round(f1_sp * 100, decimals=2)))
        table.append(str(np.round(best_threshold, decimals=3)))


        table_ls.append(table)
        auroc_sp_ls.append(auroc_sp)
        auroc_px_ls.append(auroc_px)
        f1_sp_ls.append(f1_sp)
        f1_px_ls.append(f1_px)
        aupro_px_ls.append(aupro_px)
        aupro_sp_ls.append(aupro_sp)
        ap_sp_ls.append(ap_sp)
        ap_px_ls.append(ap_px)
        iou_list_ls.append(iou)
        table_best_the.append(best_threshold)
    print('开始汇总指标')
    # logger
    table_ls.append(['mean', str(np.round(np.mean(auroc_px_ls) * 100, decimals=2)),
                     str(np.round(np.mean(aupro_px_ls) * 100, decimals=2)),
                      str(np.round(np.mean(ap_px_ls) * 100, decimals=2)),
                      str(np.round(np.mean(f1_px_ls) * 100, decimals=2)),
                      str(np.round(np.mean(iou_list_ls) * 100, decimals=2)),
                      str(np.round(np.mean(auroc_sp_ls) * 100, decimals=2)),
                      str(np.round(np.mean(aupro_sp_ls) * 100, decimals=2)),
                      str(np.round(np.mean(ap_sp_ls) * 100, decimals=2)),
                      str(np.round(np.mean(f1_sp_ls) * 100, decimals=2)),
                      str(np.round(np.mean(table_best_the), decimals=3))])
    # results = tabulate(table_ls, headers=['objects', 'auroc_px', 'aupro_px', 'ap_px', 'f1_px', 'iou',"auroc_sp","aupro_sp","ap_sp", "f1_sp", "threshold"], tablefmt="pipe")
    print('开始计算指标')
    headers = ['objects', 'auroc_px', 'aupro_px', 'ap_px', 'f1_px', 'iou', "auroc_sp", "aupro_sp", "ap_sp", "f1_sp", "threshold"]
    results = '| ' + ' | '.join(headers) + ' |\n' 
    results += '| ' + ' | '.join(['-' * len(header) for header in headers]) + ' |\n'
    for row in table_ls:
        results += '| ' + ' | '.join(map(str, row)) + ' |\n'
    logger.info("\n%s", results)
    print(args.checkpoint_path)


import shutil
def move(path):
    if os.path.exists(path):
        shutil.rmtree(path)
        os.makedirs(path)
    else:
        os.makedirs(path)
if __name__ == '__main__':
    
    torch.cuda.set_device(0)
    setup_seed(333)
    img_path = '/root/autodl-tmp/mm/clip_anomaly/self-related-work/VCP/dataset/mvisa/data/new_mvtec/bottle/test/anomaly/mvtec_contamination_000252.png'
    single_image_test(img_path)
