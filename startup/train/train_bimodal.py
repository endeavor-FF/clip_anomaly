#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@File   : train_repair.py
@Author : WangFeng
@Date   : 2025/1/19 13:08
@Desc   :
"""
import random
import numpy as np
import re
import torch.nn.functional as F
from startup.ad_clip import BiModalCLIP
from startup.utils import MVTecDataset, VisaDataset, FocalLoss, TripletLoss, evaluate, loss_function_2, \
    PairedInfoNCELoss, DualContrastiveLoss, loss_function_3, EnhancedDualLoss, BinaryDiceLoss, HybridLoss
import torch
import os
from tqdm import tqdm
from loguru import logger
import torchvision.transforms as transforms
import argparse
import torch.nn as nn


class FocalCustomLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0, reduction='mean'):
        """
        Focal Loss for pixel-wise classification.
        :param alpha: 平衡正负类别的权重因子，默认0.25
        :param gamma: 调节难易样本损失的衰减程度，默认2.0
        :param reduction: 计算方式，可选 'mean', 'sum', or 'none'
        """
        super(FocalCustomLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, pred, target):
        """
        :param pred: 形状 (batch_size, 2, 224, 224)，已 softmax 归一化的概率
        :param target: 形状 (batch_size, 224, 224)，类别索引（0：正常，1：异常）
        :return: 计算后的 Focal Loss 值
        """
        # 1. 获取类别 1（异常）的概率
        if len(pred.shape) == 4:
            p_t = pred[:, 1, :, :]  # (batch_size, 224, 224)
        else:
            p_t = pred

        # 2. 计算 focal loss 所需的 pt
        pt = p_t * target + (1 - p_t) * (1 - target)  # 如果 target=1，则用 p_t，否则用 (1 - p_t)

        # 3. 计算 focal loss
        focal_weight = self.alpha * target + (1 - self.alpha) * (1 - target)  # 类别权重
        focal_weight = focal_weight * ((1 - pt) ** self.gamma)  # 重点关注困难样本
        loss = -focal_weight * torch.log(pt + 1e-8)  # 避免 log(0) 的数值错误

        # 4. 计算最终 loss
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss  # 'none' 时返回逐像素 loss


def get_similarity_map(sm, shape):
    # sm (B,1369,2)  shape 518
    side = int(sm.shape[1] ** 0.5)  # 37
    sm = sm.reshape(sm.shape[0], side, side, -1).permute(0, 3, 1, 2)  # reshape (B,37,37,2) premute (B,2,37,37)
    sm = torch.nn.functional.interpolate(sm, shape, mode='bilinear')  # (B,2,518,518)
    sm = sm.permute(0, 2, 3, 1)
    return sm  # (B,518,518,2)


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
        "--class_list",
        type=str,
        nargs="+",
        default=[],
        help="features used",
    )
    parser.add_argument(
        "--device", type=str, default="cpu", help="running on cpu only!, default=False"
    )
    parser.add_argument("--image_size", type=int, default=336, help="image size")
    parser.add_argument("--device_id", type=int, default=0, help="image size")
    parser.add_argument('--save_path', type=str, default='../train_result')  #
    parser.add_argument('--resume_ckp', type=str, default='')  #

    parser.add_argument('--learning_rate', type=float, default=0.01)

    parser.add_argument('--batch_size', type=int, default=6)
    parser.add_argument('--save_freq', type=int, default=10)
    parser.add_argument("--epochs", type=int, default=15)  #
    parser.add_argument("--sigma", type=int, default=4, help="zero shot")
    parser.add_argument("--val_datasets_name", type=str, default='visa', help="zero shot")
    parser.add_argument("--train_datasets_name", type=str, default='mvtec', help="zero shot")
    parser.add_argument("--train_datasets_path", type=str, default='/root/autodl-tmp/Mvtec', help="zero shot")
    parser.add_argument("--experiment_name", type=str, default='baseline-debug', help="zero shot")
    parser.add_argument("--val_datasets_path", type=str, default='/root/autodl-tmp/Visa', help="zero shot")

    args = parser.parse_args()

    return args


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def train(args):
    torch.autograd.set_detect_anomaly(True)
    torch.autograd.set_detect_anomaly(True)
    torch.cuda.empty_cache()
    image_size = args.image_size
    epochs = args.epochs
    contents = ''
    batchsize = args.batch_size
    device = torch.device("cuda:{}".format(args.device_id) if torch.cuda.is_available() else "cpu")
    save_path = args.save_path
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    save_path_new = os.path.join(save_path, args.experiment_name)
    if not os.path.exists(save_path_new):
        os.makedirs(save_path_new)
    log_path = os.path.join(save_path_new, "result.txt")
    for arg in vars(args):
        logger.info(f'{arg}: {getattr(args, arg)}')
        contents += f'{arg}: {getattr(args, arg)}'

    model = BiModalCLIP(device)
    model.prompt_learner.train()
    # tokens_parameters = model.text_encoder.get_trainable_params()
    model.to(device)
    print(f'device:{device}')
    cur_epoch = 0
    if args.resume_ckp != '':
        match = re.search(r'epoch_(\d+)', args.resume_ckp)
        if match:
            epoch_number = int(match.group(1))
            cur_epoch = epoch_number
        resume_ckp = torch.load(args.resume_ckp)
        model.prompt_learner.load_state_dict(resume_ckp['prompt_learner'])
        print(f'继续训练：{cur_epoch}')
    train_lst2 = []
    accumulation_steps = 4
    for n, m in model.named_parameters():
        if 'prompt_learner' in n:
            train_lst2.append(m)

    optimizer = torch.optim.AdamW(
        [{'params': train_lst2, 'lr': 1e-3}],
        lr=args.learning_rate,
        betas=(0.5, 0.999)
    )
    train_preprocess = model.get_trans()
    val_preprocess = train_preprocess
    # train_preprocess, val_preprocess = model.get_transform()
    target_trans = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.CenterCrop(image_size),
        transforms.ToTensor()
    ])

    val_datasets_name = args.val_datasets_name
    train_datasets_name = args.train_datasets_name
    class_ckp = ''
    if len(args.class_list) == 0:
        product_list = None
    else:
        product_list = args.class_list
        print(f'训练：{product_list}')
        for c in product_list:
            class_ckp += (c + '_')
    if train_datasets_name == 'mvtec':
        train_dataset = MVTecDataset(args.train_datasets_path, transform=train_preprocess,
                                     target_transform=target_trans, mode='train', train_data='test',
                                     product_list=product_list)
    elif train_datasets_name == 'visa':
        train_dataset = VisaDataset(args.train_datasets_path, transform=train_preprocess, target_transform=target_trans,
                                    mode='train', train_data='train')
    else:
        train_dataset = None

    if val_datasets_name == 'mvtec':
        val_dataset = MVTecDataset(args.val_datasets_path, transform=val_preprocess, target_transform=target_trans,
                                   mode='test')
    elif val_datasets_name == 'visa':
        val_dataset = VisaDataset(args.val_datasets_path, transform=val_preprocess, target_transform=target_trans,
                                  mode='test', product_list=['candle', 'chewinggum', 'macaroni2', 'capsules'])  #
    else:
        val_dataset = None

    train_dataloader = torch.utils.data.DataLoader(train_dataset, batch_size=batchsize, shuffle=True)
    val_dataloader = torch.utils.data.DataLoader(val_dataset, batch_size=1, shuffle=False)
    # print(model)
    loss_focal = FocalCustomLoss()
    loss_dice = BinaryDiceLoss()
    hybridLoss = HybridLoss()
    for epoch in range(epochs - cur_epoch):
        epoch += 1
        loss_list = []
        idx = 0

        train_tqdm = tqdm(train_dataloader)

        for items in train_tqdm:
            idx += 1
            image = items['img'].to(device)
            gt = items['img_mask'].squeeze().to(device)
            normal = items['normal_img'].to(device)
            gt[gt > 0.5], gt[gt < 0.5] = 1, 0
            new_final_inference_lst, text_feat_cls, new_final_reference_lst = model(image, normal)

            cos_sim = F.cosine_similarity(text_feat_cls[:, 0, :], text_feat_cls[:, 1, :], dim=1)
            print(f'epoch:{epoch}cos_sim:{cos_sim.sum()}')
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
                multimodal_map = torch.nn.functional.interpolate(multimodal_map, image_size, mode='bilinear')
                multimodal_map = torch.softmax(multimodal_map, dim=1)
                multimodal_map_lst.append(multimodal_map)
            loss_main = 0
            for num in range(len(multimodal_map_lst)):
                loss_main += hybridLoss(multimodal_map_lst[num][:, 1, :, :], gt)
            loss_main /= len(multimodal_map_lst)
            loss_main += hybridLoss(visual_map, gt)
            loss_main.backward()  # 计算梯度
            if idx % accumulation_steps == 0 or (idx + 1 == len(train_tqdm)):
                optimizer.step()
                optimizer.zero_grad()
                loss_list.append(loss_main)
                print(
                    f'epoch:{epoch + cur_epoch}_batch:{idx}  loss_base:{loss_main.item()}\n')
                contents += f'epoch:{epoch + cur_epoch}_batch:{idx}  loss_base:{loss_main.item()}\n'
                del new_final_inference, text_feat_cls, new_final_reference, loss_main
                torch.cuda.empty_cache()
            else:
                print('accumulating')

            # if idx % accumulation_steps == 0:
            #     optimizer.step()
            #     optimizer.zero_grad()
            #     loss_list.append(loss_main)
            #     print(
            #         f'epoch:{epoch + cur_epoch}_batch:{idx}  loss_base:{loss_main.item()}\n')
            #     contents += f'epoch:{epoch + cur_epoch}_batch:{idx}  loss_base:{loss_main.item()}\n'
            #     del new_final_inference, text_feat_cls, new_final_reference, loss_main
            #     torch.cuda.empty_cache()
            # else:
            #     print(f'epoch:{epoch + cur_epoch}_batch_{idx}   accumulating')
        # -------------------------------Start Evaluation ------------------------------------#
        # if epoch % 15 == 0:
        #     content, pix_auroc, pix_aupro, img_ap, img_auroc = '', '', '', '', ''
        #     # pix_auroc, pix_aupro, img_ap, img_auroc, content = evaluate(val_dataloader, model, device)
        #     try:
        #         pix_auroc, pix_aupro, img_ap, img_auroc, content = evaluate(val_dataloader, model, device)
        #     except:
        #         print('1')
        #
        #     logger.info(f'#########Evaluation_{epoch}#########:\n{content}')
        #     contents += f'#########Evaluation_{epoch}#########:\n{content}'
        #     logger.info(f'pix_auroc:{pix_auroc}, pix_aupro:{pix_aupro}, img_ap:{img_ap}, img_auroc:{img_auroc}')
        #     contents += f'pix_auroc:{pix_auroc}, pix_aupro:{pix_aupro}, img_ap:{img_ap}, img_auroc:{img_auroc}'
        # ---------------------------- End evaluation ----------------------------------------#
        # logger.info(f'epoch_{epoch + cur_epoch}#### gate_mean:{np.mean([i for i in gate_mean])} std:{np.mean([i for i in noise_std])}\n')
        # contents += f'epoch_{epoch + cur_epoch}#### gate_mean:{np.mean([i for i in gate_mean])} std:{np.mean([i for i in noise_std])}\n'

        logger.info(
            f'epoch_{epoch + cur_epoch}#### loss_base:{np.mean([i.detach().cpu() for i in loss_list])}  \n')
        contents += f'epoch_{epoch + cur_epoch}#### loss_base:{np.mean([i.detach().cpu() for i in loss_list])}\n'
        if (epoch + cur_epoch) % args.save_freq == 0:
            ckp_path = os.path.join(save_path_new, f'{class_ckp}epoch_' + str(epoch + cur_epoch) + '.pth')
            save_dict = {
                'prompt_learner': model.prompt_learner.state_dict()}
            torch.save(save_dict, ckp_path)
    with open(log_path, 'w', encoding='utf-8') as file:
        file.write(contents)


if __name__ == '__main__':
    args = get_args()
    setup_seed(444)
    train(args)
    '''
    idx:6:x_len:1370
    idx:12:x_len:2
    idx:18:x_len:2
    idx:24:x_len:2
    '''
    # similarity = torch.randn(22,2,28,28)
    # sm = torch.nn.functional.interpolate(similarity, 224, mode='bilinear')
    # sm = sm.permute(0, 2, 3, 1)
    # print(sm.shape)

    # loss_focal = FocalLoss()
    # m = torch.randn(14, 2, 244, 244)
    # m = m.softmax(dim=1)
    # gt = torch.randn(14, 244, 244)
    # gt[gt > 0], gt[gt <= 0] = 1, 0
    # loss = loss_focal(m, gt)
    # loss_dice = BinaryDiceLoss()
