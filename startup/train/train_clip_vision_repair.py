#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@File   : train_clip_vision.py
@Author : WangFeng
@Date   : 2025/1/19 13:08
@Desc   :
"""
import random
import numpy as np
import re
import torch.nn.functional as F
from startup.ad_clip import CLIPVisionWithRepair
from startup.utils import MVTecDataset, VisaDataset, FocalLoss, BinaryDiceLoss, evaluate, loss_function
import torch
import os
from tqdm import tqdm
from loguru import logger
import torchvision.transforms as transforms
import argparse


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
        "--device", type=str, default="cpu", help="running on cpu only!, default=False"
    )
    parser.add_argument("--image_size", type=int, default=518, help="image size")
    parser.add_argument("--device_id", type=int, default=0, help="image size")
    parser.add_argument('--save_path', type=str, default='../train_result')  #
    parser.add_argument('--resume_ckp', type=str, default='')  #

    parser.add_argument('--learning_rate', type=float, default=0.01)

    parser.add_argument('--batch_size', type=int, default=6)
    parser.add_argument('--save_freq', type=int, default=2)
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
    features_list = args.features_list
    for arg in vars(args):
        logger.info(f'{arg}: {getattr(args, arg)}')
        contents += f'{arg}: {getattr(args, arg)}'

    model = CLIPVisionWithRepair(args)
    model.prompt_learner.train()
    model.repair_learner.train()
    model.repair_decoder.train()
    model.to(device)
    cur_epoch = 0
    if args.resume_ckp != '':
        match = re.search(r'epoch_(\d+)', args.resume_ckp)
        if match:
            epoch_number = int(match.group(1))
            cur_epoch = epoch_number
        resume_ckp = torch.load(args.resume_ckp)
        model.prompt_learner.load_state_dict(resume_ckp['prompt_learner'])
        model.repair_learner.load_state_dict(resume_ckp['repair_learner'])
        print(f'继续训练：{cur_epoch}')
    # train_lst = []
    # train_lst2 = []
    # train_lst3 = []
    # for n, m in model.named_parameters():
    #     if 'unified_attn' in n:
    #         train_lst2.append(m)  # 5e-5
    #     elif 'channel_linear' in n or 'repair_learner' in n:
    #         train_lst.append(m)  # 1e-4
    #     elif 'meta_net' in n:
    #         train_lst3.append(m)
    #
    # optimizer = torch.optim.Adam(
    #     [{'params': train_lst, 'lr': 1e-4, 'weight_decay': 0.007},
    #      {'params': train_lst2, 'lr': 1e-5, 'weight_decay': 0.007},
    #      {'params': train_lst3, 'lr': 1e-2, 'weight_decay': 0.001}],
    #     betas=(0.5, 0.999)
    # )
    train_lst = []
    train_lst2 = []
    for n, m in model.named_parameters():
        if 'prompt_learner' in n:
            train_lst.append(m)
        if 'repair_learner' in n:
            train_lst2.append(m)
        if 'repair_decoder' in n:
            train_lst.append(m)

    optimizer = torch.optim.AdamW(
        [{'params': train_lst, 'lr': args.learning_rate}, {'params': train_lst2, 'lr': 1e-4}], lr=args.learning_rate,
        betas=(0.5, 0.999)
    )
    train_preprocess, val_preprocess = model.get_transform()
    target_trans = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.CenterCrop(image_size),
        transforms.ToTensor()
    ])

    val_datasets_name = args.val_datasets_name
    train_datasets_name = args.train_datasets_name

    if train_datasets_name == 'mvtec':
        train_dataset = MVTecDataset(args.train_datasets_path, transform=train_preprocess,
                                     target_transform=target_trans, mode='train', train_data='test')
    elif train_datasets_name == 'visa':
        train_dataset = VisaDataset(args.train_datasets_path, transform=train_preprocess, target_transform=target_trans,
                                    mode='train', train_data='test')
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

    loss_focal = FocalLoss()
    loss_dice = BinaryDiceLoss()
    print(model)
    accumulation_steps = 4
    for epoch in range(epochs):
        epoch += 1
        loss_list = []
        loss_bases = []
        diff_loss_list = []
        idx = 0
        train_tqdm = tqdm(train_dataloader)
        for items in train_tqdm:
            idx += 1
            image = items['img'].to(device)
            class_name = items['cls_name']
            labels = items['anomaly']
            anomaly_map_list, text_probs, sim_map = model(image, class_name)  # torch.Size([5])
            gt = items['img_mask'].squeeze().to(device)
            gt[gt > 0.5], gt[gt < 0.5] = 1, 0
            target_sim = torch.where(gt.bool(), -1.0, 1.0)
            loss_repair = F.mse_loss(sim_map, target_sim)

            # image_loss = F.binary_cross_entropy(text_probs, label.float().cuda())
            # image_loss_list.append(image_loss.item())
            # 4 b 2 h w
            loss_base = 0
            for num in range(len(anomaly_map_list)):
                loss_base += loss_focal(anomaly_map_list[num], gt)
                loss_base += loss_dice(anomaly_map_list[num][:, 1, :, :], gt)  # b,518,518
            # pre_feats, post_feats = pair_feats
            # for i, label in enumerate(labels):
            #     loss_repair += loss_function(pre_feats[i, 1:, :], post_feats[i, 1:, :], label)

            loss_sum = loss_base + loss_repair

            loss_sum.backward()
            if idx % accumulation_steps == 0:
                optimizer.step()
                optimizer.zero_grad()
                loss_bases.append(loss_base)
                diff_loss_list.append(loss_repair)
                print(
                    f'epoch:{epoch + cur_epoch}_batch:{idx}  loss_bases:{loss_bases.item()} loss_repair:{loss_repair.item()}\n')
                contents += f'epoch:{epoch + cur_epoch}_batch:{idx}  loss_bases:{loss_bases.item()} loss_repair:{loss_repair.item()}\n'
                del loss_sum, loss_base, loss_repair
                torch.cuda.empty_cache()
            else:
                print(f'epoch:{epoch + cur_epoch}_batch_{idx}   accumulating')
        # # -------------------------------Start Evaluation ------------------------------------#
        # if (epoch + cur_epoch) % 15 == 0:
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
        # # ---------------------------- End evaluation ----------------------------------------#

        logger.info(
            f'epoch_{epoch + cur_epoch}#### loss_base:{np.mean([i.detach().cpu() for i in loss_bases])} repair_loss:{np.mean([i.detach().cpu() for i in diff_loss_list])}\n ')
        contents += f'epoch_{epoch + cur_epoch}#### loss_base:{np.mean([i.detach().cpu() for i in loss_bases])} repair_loss:{np.mean([i.detach().cpu() for i in diff_loss_list])}\n '
        if (epoch + cur_epoch) % args.save_freq == 0:
            ckp_path = os.path.join(save_path_new, 'epoch_' + str(epoch + cur_epoch) + '.pth')
            save_dict = {'prompt_learner': model.prompt_learner.state_dict(),
                         'repair_learner': model.repair_learner.state_dict(),
                         'repair_decoder': model.repair_decoder.state_dict()}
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
