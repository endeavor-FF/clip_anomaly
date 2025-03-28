import torch
from dataset import get_data_transforms, load_data
from torchvision.datasets import ImageFolder
import numpy as np
from torch.utils.data import DataLoader
from resnet import resnet18, resnet34, resnet50, wide_resnet50_2
from de_resnet import de_resnet18, de_resnet50, de_wide_resnet50_2
from dataset import MVTecDataset
from torch.nn import functional as F
from sklearn.metrics import roc_auc_score
import cv2
import matplotlib.pyplot as plt
from sklearn.metrics import auc
from skimage import measure
import pandas as pd
from numpy import ndarray
from statistics import mean
from scipy.ndimage import gaussian_filter
from sklearn import manifold
from matplotlib.ticker import NullFormatter
from scipy.spatial.distance import pdist
import matplotlib
import pickle
import re
from PIL import Image
from sklearn.metrics import roc_auc_score, roc_curve


def find_optimal_threshold_roc(score_map, gt_mask):
    """
    使用 ROC 曲线找到最优阈值（基于 Youden’s J 统计量）

    参数:
    - score_map: 异常得分图，形状 (H, W)
    - gt_mask: 真实掩膜，形状 (H, W)，值 0 或 1
    返回:
    - optimal_threshold: 最优阈值
    - auc: ROC-AUC 分数
    """
    # 展平数组
    score_flat = score_map.flatten()
    gt_flat = gt_mask.flatten()

    # 计算 ROC-AUC
    auc = roc_auc_score(gt_flat, score_flat)

    # 计算 ROC 曲线
    fpr, tpr, thresholds = roc_curve(gt_flat, score_flat)

    # 计算 Youden’s J 统计量
    j_scores = tpr - fpr
    optimal_idx = np.argmax(j_scores)
    optimal_threshold = thresholds[optimal_idx]

    return optimal_threshold, auc


def visualize_image_list(images, labels, save_path, cols=3, figsize=(15, 5)):
    """
    将图像列表绘制在一个画布中，每个子图下方标注对应的标签

    参数:
    - images: 图像列表，每个图像为 NumPy 数组，形状可以是 (H, W) 或 (H, W, C)
    - labels: 标签列表，与图像一一对应
    - cols: 每行显示的图像数量，默认 3
    - figsize: 画布大小，默认 (15, 5)
    """
    # 检查输入有效性
    assert len(images) == len(labels), "图像数量和标签数量必须一致"
    num_images = len(images)

    # 计算行数
    rows = int(np.ceil(num_images / cols))

    # 创建子图
    fig, axes = plt.subplots(rows, cols, figsize=figsize)

    # 如果只有一行或一列，调整 axes 的维度
    if rows == 1:
        axes = np.array([axes]) if cols == 1 else axes[np.newaxis, :]
    if cols == 1:
        axes = axes[:, np.newaxis]

    # 展平 axes 以便迭代
    axes_flat = axes.flatten()

    # 绘制每个图像并添加标签
    for i in range(num_images):
        ax = axes_flat[i]
        img = images[i]

        # 检查图像维度并显示
        if img.ndim == 2:  # 单通道图像
            im = ax.imshow(img, cmap='gray')
        elif img.ndim == 3 and img.shape[-1] in [1, 3, 4]:  # RGB 或 RGBA
            im = ax.imshow(img)
        else:
            raise ValueError(f"图像 {i} 的形状 {img.shape} 不支持")

        # 添加标签
        ax.set_title(labels[i], fontsize=12, pad=10)
        ax.axis("off")

    # 隐藏多余的子图
    for i in range(num_images, len(axes_flat)):
        fig.delaxes(axes_flat[i])

    # 调整布局
    plt.tight_layout()
    plt.show()
    plt.savefig(f"{save_path}.pdf", bbox_inches="tight")
    plt.close()


def visualize_image_list_per(images, labels, save_path_prefix, figsize=(6, 6)):
    """
    将图像列表中的每个图像绘制为单独的图，并标注对应的标签，保存为独立文件。

    Parameters:
        images (list): List of images, each as a NumPy array with shape (H, W) or (H, W, C).
        labels (list): List of labels corresponding to each image.
        save_path_prefix (str): Prefix for the saved file paths (e.g., './output/image').
        figsize (tuple, optional): Figure size for each plot. Defaults to (5, 5).

    Returns:
        None: Saves each image as a separate high-resolution PDF file.
    """
    # 检查输入有效性
    if len(images) != len(labels):
        raise ValueError("图像数量和标签数量必须一致")
    num_images = len(images)

    # 遍历每个图像并单独绘制
    for i in range(num_images):
        img = images[i]
        label = labels[i]

        # 创建新的画布
        plt.figure(figsize=figsize, dpi=300)

        # 检查图像维度并显示
        if img.ndim == 2:  # 单通道图像
            plt.imshow(img, cmap='gray')
        elif img.ndim == 3 and img.shape[-1] in [1, 3, 4]:  # RGB 或 RGBA
            plt.imshow(img)
        else:
            raise ValueError(f"图像 {i} 的形状 {img.shape} 不支持")

        # 添加标题（标签）
        plt.title(label, fontsize=12, pad=10, weight='bold')

        # 关闭坐标轴
        plt.axis('off')

        # 保存图像
        save_path = f"{save_path_prefix}_{i:03d}_{label}.pdf"  # e.g., './output/image_000.pdf'
        plt.savefig(save_path, bbox_inches='tight', facecolor='white', edgecolor='none')

        # 关闭当前画布，避免内存占用
        plt.close()


def cal_anomaly_map(fs_list, ft_list, out_size=224, amap_mode='mul'):
    if amap_mode == 'mul':
        anomaly_map = np.ones([out_size, out_size])
    else:
        anomaly_map = np.zeros([out_size, out_size])
    a_map_list = []
    for i in range(len(ft_list)):
        fs = fs_list[i]
        ft = ft_list[i]
        # fs_norm = F.normalize(fs, p=2)
        # ft_norm = F.normalize(ft, p=2)
        a_map = 1 - F.cosine_similarity(fs, ft)
        a_map = torch.unsqueeze(a_map, dim=1)
        a_map = F.interpolate(a_map, size=out_size, mode='bilinear', align_corners=True)
        a_map = a_map[0, 0, :, :].to('cpu').detach().numpy()
        a_map_list.append(a_map)
        if amap_mode == 'mul':
            anomaly_map *= a_map
        else:
            anomaly_map += a_map
    return anomaly_map, a_map_list


def show_cam_on_image(img, anomaly_map, alpha=0.3):
    # if anomaly_map.shape != img.shape:
    #    anomaly_map = cv2.applyColorMap(np.uint8(anomaly_map), cv2.COLORMAP_JET)
    # cam = np.float32(anomaly_map) / 255 + np.float32(img) / 255
    heatmap = np.float32(anomaly_map) / 255
    img = np.float32(img) / 255
    cam = alpha * heatmap + (1 - alpha) * img  # 线性加权
    cam = cam / np.max(cam)
    return np.uint8(255 * cam)


def min_max_norm(image, eps=1e-6):
    a_min, a_max = image.min(), image.max()
    return (image - a_min) / (a_max - a_min + eps)


def cvt2heatmap(gray):
    gray = cv2.GaussianBlur(gray, (9, 9), 0)
    heatmap = cv2.applyColorMap(255 - np.uint8(gray), cv2.COLORMAP_TURBO)
    return heatmap


def evaluation(encoder, bn, decoder, dataloader, device, _class_=None):
    # _, t_bn = resnet50(pretrained=True)
    # bn.load_state_dict(bn.state_dict())
    bn.eval()
    # bn.training = False
    # t_bn.to(device)
    # t_bn.load_state_dict(bn.state_dict())
    decoder.eval()
    gt_list_px = []
    pr_list_px = []
    gt_list_sp = []
    pr_list_sp = []
    aupro_list = []
    with torch.no_grad():
        for img, gt, label, _ in dataloader:

            img = img.to(device)
            inputs = encoder(img)
            outputs = decoder(bn(inputs))
            anomaly_map, _ = cal_anomaly_map(inputs, outputs, img.shape[-1], amap_mode='a')
            anomaly_map = gaussian_filter(anomaly_map, sigma=4)
            gt[gt > 0.5] = 1
            gt[gt <= 0.5] = 0
            if label.item() != 0:
                aupro_list.append(compute_pro(gt.squeeze(0).cpu().numpy().astype(int),
                                              anomaly_map[np.newaxis, :, :]))
            gt_list_px.extend(gt.cpu().numpy().astype(int).ravel())
            pr_list_px.extend(anomaly_map.ravel())
            gt_list_sp.append(np.max(gt.cpu().numpy().astype(int)))
            pr_list_sp.append(np.max(anomaly_map))

        # ano_score = (pr_list_sp - np.min(pr_list_sp)) / (np.max(pr_list_sp) - np.min(pr_list_sp))
        # vis_data = {}
        # vis_data['Anomaly Score'] = ano_score
        # vis_data['Ground Truth'] = np.array(gt_list_sp)
        # print(type(vis_data))
        # np.save('vis.npy',vis_data)
        # with open('{}_vis.pkl'.format(_class_), 'wb') as f:
        #    pickle.dump(vis_data, f, pickle.HIGHEST_PROTOCOL)

        auroc_px = round(roc_auc_score(gt_list_px, pr_list_px), 3)
        auroc_sp = round(roc_auc_score(gt_list_sp, pr_list_sp), 3)
    return auroc_px, auroc_sp, round(np.mean(aupro_list), 3)


def test(_class_):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(device)
    print(_class_)

    data_transform, gt_transform = get_data_transforms(256, 256)
    test_path = '../mvtec/' + _class_
    ckp_path = './checkpoints/' + 'rm_1105_wres50_ff_mm_' + _class_ + '.pth'
    test_data = MVTecDataset(root=test_path, transform=data_transform, gt_transform=gt_transform, phase="test")
    test_dataloader = torch.utils.data.DataLoader(test_data, batch_size=1, shuffle=False)
    encoder, bn = wide_resnet50_2(pretrained=True)
    encoder = encoder.to(device)
    bn = bn.to(device)
    encoder.eval()
    decoder = de_wide_resnet50_2(pretrained=False)
    decoder = decoder.to(device)
    ckp = torch.load(ckp_path)
    for k, v in list(ckp['bn'].items()):
        if 'memory' in k:
            ckp['bn'].pop(k)
    decoder.load_state_dict(ckp['decoder'])
    bn.load_state_dict(ckp['bn'])
    auroc_px, auroc_sp, aupro_px = evaluation(encoder, bn, decoder, test_dataloader, device, _class_)
    print(_class_, ':', auroc_px, ',', auroc_sp, ',', aupro_px)
    return auroc_px


import os


def visualization(_class_):
    print(_class_)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(device)

    data_transform, gt_transform = get_data_transforms(256, 256)
    test_path = '../mvtec/' + _class_
    ckp_path = './checkpoints/' + 'rm_1105_wres50_ff_mm_' + _class_ + '.pth'
    test_data = MVTecDataset(root=test_path, transform=data_transform, gt_transform=gt_transform, phase="test")
    test_dataloader = torch.utils.data.DataLoader(test_data, batch_size=1, shuffle=False)

    encoder, bn = wide_resnet50_2(pretrained=True)
    encoder = encoder.to(device)
    bn = bn.to(device)

    encoder.eval()
    decoder = de_wide_resnet50_2(pretrained=False)
    decoder = decoder.to(device)
    ckp = torch.load(ckp_path)
    for k, v in list(ckp['bn'].items()):
        if 'memory' in k:
            ckp['bn'].pop(k)
    decoder.load_state_dict(ckp['decoder'])
    bn.load_state_dict(ckp['bn'])

    count = 0
    with torch.no_grad():
        for img, gt, label, _ in test_dataloader:
            if (label.item() == 0):
                continue
            # if count <= 10:
            #    count += 1
            #    continue

            decoder.eval()
            bn.eval()

            img = img.to(device)
            inputs = encoder(img)
            outputs = decoder(bn(inputs))

            # inputs.append(feature)
            # inputs.append(outputs)
            # t_sne(inputs)

            anomaly_map, amap_list = cal_anomaly_map([inputs[-1]], [outputs[-1]], img.shape[-1], amap_mode='a')
            anomaly_map = gaussian_filter(anomaly_map, sigma=4)
            ano_map = min_max_norm(anomaly_map)
            ano_map = cvt2heatmap(ano_map * 255)
            img = cv2.cvtColor(img.permute(0, 2, 3, 1).cpu().numpy()[0] * 255, cv2.COLOR_BGR2RGB)
            img = np.uint8(min_max_norm(img) * 255)
            # if not os.path.exists('./results_all/'+_class_):
            #    os.makedirs('./results_all/'+_class_)
            # cv2.imwrite('./results_all/'+_class_+'/'+str(count)+'_'+'org.png',img)
            # plt.imshow(img)
            # plt.axis('off')
            # plt.savefig('org.png')
            # plt.show()
            ano_map = show_cam_on_image(img, ano_map)
            # cv2.imwrite('./results_all/'+_class_+'/'+str(count)+'_'+'ad.png', ano_map)
            plt.imshow(ano_map)
            plt.axis('off')
            # plt.savefig('ad.png')
            plt.show()

            gt = gt.cpu().numpy().astype(int)[0][0] * 255
            # cv2.imwrite('./results/'+_class_+'_'+str(count)+'_'+'gt.png', gt)

            # b, c, h, w = inputs[2].shape
            # t_feat = F.normalize(inputs[2], p=2).view(c, -1).permute(1, 0).cpu().numpy()
            # s_feat = F.normalize(outputs[2], p=2).view(c, -1).permute(1, 0).cpu().numpy()
            # c = 1-min_max_norm(cv2.resize(anomaly_map,(h,w))).flatten()
            # print(c.shape)
            # t_sne([t_feat, s_feat], c)
            # assert 1 == 2

            # name = 0
            # for anomaly_map in amap_list:
            #    anomaly_map = gaussian_filter(anomaly_map, sigma=4)
            #    ano_map = min_max_norm(anomaly_map)
            #    ano_map = cvt2heatmap(ano_map * 255)
            # ano_map = show_cam_on_image(img, ano_map)
            # cv2.imwrite(str(name) + '.png', ano_map)
            # plt.imshow(ano_map)
            # plt.axis('off')
            # plt.savefig(str(name) + '.png')
            # plt.show()
            #    name+=1
            count += 1
            # if count>20:
            #    return 0
            # assert 1==2


def vis_nd(name, _class_):
    print(name, ':', _class_)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(device)

    ckp_path = './checkpoints/' + name + '_' + str(_class_) + '.pth'
    train_dataloader, test_dataloader = load_data(name, _class_, batch_size=16)

    encoder, bn = resnet18(pretrained=True)
    encoder = encoder.to(device)
    bn = bn.to(device)
    encoder.eval()
    decoder = de_resnet18(pretrained=False)
    decoder = decoder.to(device)

    ckp = torch.load(ckp_path)

    decoder.load_state_dict(ckp['decoder'])
    bn.load_state_dict(ckp['bn'])
    decoder.eval()
    bn.eval()

    gt_list_sp = []
    prmax_list_sp = []
    prmean_list_sp = []

    count = 0
    with torch.no_grad():
        for img, label in test_dataloader:
            if img.shape[1] == 1:
                img = img.repeat(1, 3, 1, 1)
            # if count <= 10:
            #    count += 1
            #    continue
            img = img.to(device)
            inputs = encoder(img)
            # print(inputs[-1].shape)
            outputs = decoder(bn(inputs))

            anomaly_map, amap_list = cal_anomaly_map(inputs, outputs, img.shape[-1], amap_mode='a')
            # anomaly_map = gaussian_filter(anomaly_map, sigma=4)
            ano_map = min_max_norm(anomaly_map)
            ano_map = cvt2heatmap(ano_map * 255)
            img = cv2.cvtColor(img.permute(0, 2, 3, 1).cpu().numpy()[0] * 255, cv2.COLOR_BGR2RGB)
            img = np.uint8(min_max_norm(img) * 255)
            cv2.imwrite('./nd_results/' + name + '_' + str(_class_) + '_' + str(count) + '_' + 'org.png', img)
            # plt.imshow(img)
            # plt.axis('off')
            # plt.savefig('org.png')
            # plt.show()
            ano_map = show_cam_on_image(img, ano_map)
            cv2.imwrite('./nd_results/' + name + '_' + str(_class_) + '_' + str(count) + '_' + 'ad.png', ano_map)
            # plt.imshow(ano_map)
            # plt.axis('off')
            # plt.savefig('ad.png')
            # plt.show()

            # gt = gt.cpu().numpy().astype(int)[0][0]*255
            # cv2.imwrite('./results/'+_class_+'_'+str(count)+'_'+'gt.png', gt)

            # b, c, h, w = inputs[2].shape
            # t_feat = F.normalize(inputs[2], p=2).view(c, -1).permute(1, 0).cpu().numpy()
            # s_feat = F.normalize(outputs[2], p=2).view(c, -1).permute(1, 0).cpu().numpy()
            # c = 1-min_max_norm(cv2.resize(anomaly_map,(h,w))).flatten()
            # print(c.shape)
            # t_sne([t_feat, s_feat], c)
            # assert 1 == 2

            # name = 0
            # for anomaly_map in amap_list:
            #    anomaly_map = gaussian_filter(anomaly_map, sigma=4)
            #    ano_map = min_max_norm(anomaly_map)
            #    ano_map = cvt2heatmap(ano_map * 255)
            # ano_map = show_cam_on_image(img, ano_map)
            # cv2.imwrite(str(name) + '.png', ano_map)
            # plt.imshow(ano_map)
            # plt.axis('off')
            # plt.savefig(str(name) + '.png')
            # plt.show()
            #    name+=1
            # count += 1
            # if count>40:
            #    return 0
            # assert 1==2
            gt_list_sp.extend(label.cpu().data.numpy())
            prmax_list_sp.append(np.max(anomaly_map))
            prmean_list_sp.append(np.sum(anomaly_map))  # np.sum(anomaly_map.ravel().argsort()[-1:][::-1]))

        gt_list_sp = np.array(gt_list_sp)
        indx1 = gt_list_sp == _class_
        indx2 = gt_list_sp != _class_
        gt_list_sp[indx1] = 0
        gt_list_sp[indx2] = 1

        ano_score = (prmean_list_sp - np.min(prmean_list_sp)) / (np.max(prmean_list_sp) - np.min(prmean_list_sp))
        vis_data = {}
        vis_data['Anomaly Score'] = ano_score
        vis_data['Ground Truth'] = np.array(gt_list_sp)
        # print(type(vis_data))
        # np.save('vis.npy',vis_data)
        with open('vis.pkl', 'wb') as f:
            pickle.dump(vis_data, f, pickle.HIGHEST_PROTOCOL)


def compute_pro(masks: ndarray, amaps: ndarray, num_th: int = 200) -> None:
    """Compute the area under the curve of per-region overlaping (PRO) and 0 to 0.3 FPR
    Args:
        category (str): Category of product
        masks (ndarray): All binary masks in test. masks.shape -> (num_test_data, h, w)
        amaps (ndarray): All anomaly maps in test. amaps.shape -> (num_test_data, h, w)
        num_th (int, optional): Number of thresholds
    """

    assert isinstance(amaps, ndarray), "type(amaps) must be ndarray"
    assert isinstance(masks, ndarray), "type(masks) must be ndarray"
    assert amaps.ndim == 3, "amaps.ndim must be 3 (num_test_data, h, w)"
    assert masks.ndim == 3, "masks.ndim must be 3 (num_test_data, h, w)"
    assert amaps.shape == masks.shape, "amaps.shape and masks.shape must be same"
    assert set(masks.flatten()) == {0, 1}, "set(masks.flatten()) must be {0, 1}"
    assert isinstance(num_th, int), "type(num_th) must be int"

    df = pd.DataFrame([], columns=["pro", "fpr", "threshold"])
    binary_amaps = np.zeros_like(amaps, dtype=np.bool)

    min_th = amaps.min()
    max_th = amaps.max()
    delta = (max_th - min_th) / num_th

    for th in np.arange(min_th, max_th, delta):
        binary_amaps[amaps <= th] = 0
        binary_amaps[amaps > th] = 1

        pros = []
        for binary_amap, mask in zip(binary_amaps, masks):
            for region in measure.regionprops(measure.label(mask)):
                axes0_ids = region.coords[:, 0]
                axes1_ids = region.coords[:, 1]
                tp_pixels = binary_amap[axes0_ids, axes1_ids].sum()
                pros.append(tp_pixels / region.area)

        inverse_masks = 1 - masks
        fp_pixels = np.logical_and(inverse_masks, binary_amaps).sum()
        fpr = fp_pixels / inverse_masks.sum()

        df = df.append({"pro": mean(pros), "fpr": fpr, "threshold": th}, ignore_index=True)

    # Normalize FPR from 0 ~ 1 to 0 ~ 0.3
    df = df[df["fpr"] < 0.3]
    df["fpr"] = df["fpr"] / df["fpr"].max()

    pro_auc = auc(df["fpr"], df["pro"])
    return pro_auc


def detection(encoder, bn, decoder, dataloader, device, _class_):
    # _, t_bn = resnet50(pretrained=True)
    bn.load_state_dict(bn.state_dict())
    bn.eval()
    # t_bn.to(device)
    # t_bn.load_state_dict(bn.state_dict())
    decoder.eval()
    gt_list_sp = []
    prmax_list_sp = []
    prmean_list_sp = []
    with torch.no_grad():
        for img, label in dataloader:

            img = img.to(device)
            if img.shape[1] == 1:
                img = img.repeat(1, 3, 1, 1)
            label = label.to(device)
            inputs = encoder(img)
            outputs = decoder(bn(inputs))
            anomaly_map, _ = cal_anomaly_map(inputs, outputs, img.shape[-1], 'acc')
            anomaly_map = gaussian_filter(anomaly_map, sigma=4)

            gt_list_sp.extend(label.cpu().data.numpy())
            prmax_list_sp.append(np.max(anomaly_map))
            prmean_list_sp.append(np.sum(anomaly_map))  # np.sum(anomaly_map.ravel().argsort()[-1:][::-1]))

        gt_list_sp = np.array(gt_list_sp)
        indx1 = gt_list_sp == _class_
        indx2 = gt_list_sp != _class_
        gt_list_sp[indx1] = 0
        gt_list_sp[indx2] = 1

        auroc_sp_max = round(roc_auc_score(gt_list_sp, prmax_list_sp), 4)
        auroc_sp_mean = round(roc_auc_score(gt_list_sp, prmean_list_sp), 4)
    return auroc_sp_max, auroc_sp_mean


def score_to_binary(score_map, threshold):
    """将得分图转为二值图"""
    return (score_map >= threshold).astype(np.uint8)


def visual_total(ckp_path, save_path, _class_):
    if not os.path.exists(save_path):
        os.mkdir(save_path)

    print(_class_)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(device)
    pattern = r'/(\w+)/(\d+)\.png$'
    data_transform, gt_transform = get_data_transforms(256, 256)
    target_size = (256, 256)
    test_data = MVTecDataset(root=f'/root/autodl-tmp/MPDD/{_class_}', transform=data_transform,
                             gt_transform=gt_transform,
                             phase="test")
    test_dataloader = torch.utils.data.DataLoader(test_data, batch_size=1, shuffle=False)
    encoder, bn = wide_resnet50_2(pretrained=True)
    encoder = encoder.to(device)
    bn = bn.to(device)
    encoder.eval()
    decoder = de_wide_resnet50_2(pretrained=False)
    decoder = decoder.to(device)

    ckp = torch.load(ckp_path)
    # for k, v in list(ckp['bn'].items()):
    #    if 'memory' in k:
    #        ckp['bn'].pop(k)

    decoder.load_state_dict(ckp['decoder'])
    bn.load_state_dict(ckp['bn'])
    decoder.eval()
    bn.eval()

    with torch.no_grad():
        # img, gt, label, img_type, img_path
        idx = 0
        for img, gt, label, _, img_path in test_dataloader:
            if (label.item() == 0):
                continue
            decoder.eval()
            bn.eval()
            idx += 1
            img = img.to(device)
            inputs = encoder(img)
            gt[gt >= 0.5], gt[gt < 0.5] = 1, 0
            # inputs = [i.detach().cpu() for i in inputs]

            outputs = decoder(bn(inputs))
            inputs = [i.detach().cpu() for i in inputs]
            outputs = [i.detach().cpu() for i in outputs]
            match = re.search(pattern, img_path[0])
            if match:
                category = match.group(1)  # 提取 major_rust
                img_id = match.group(2)  # 提取 013
            else:
                category = '_default'
                img_id = f'{idx}'
            # gt = gt.cpu().numpy().astype(int)[0][0] * 255
            anomaly_map, amap_list = cal_anomaly_map(inputs, outputs, img.shape[-1], amap_mode='a')
            ori_img = np.array(Image.open(img_path[0]).resize(target_size))  # 224 224 3
            ano_map = min_max_norm(anomaly_map)
            ano_map = cvt2heatmap(ano_map * 255)
            ad_vis = show_cam_on_image(ori_img, ano_map)
            optimal_thresh, auc = find_optimal_threshold_roc(anomaly_map, gt)
            heat_map = []
            for map in amap_list:
                ano_map = min_max_norm(map)
                ano_map = cvt2heatmap(ano_map * 255)
                ad_vis = show_cam_on_image(ori_img, ano_map)
                heat_map.append(ad_vis)
            lays = [f'Layer{i + 1}_HeatMap' for i in range(len(heat_map))]

            binary_map = score_to_binary(anomaly_map, optimal_thresh)
            gt = gt.cpu().numpy().astype(int)[0][0] * 255
            if not os.path.exists(os.path.join(save_path, _class_)):
                os.mkdir(os.path.join(save_path, _class_))
            if not os.path.exists(os.path.join(save_path, _class_, category)):
                os.mkdir(os.path.join(save_path, _class_, category))
            visualize_image_list([ori_img, ad_vis, *heat_map, binary_map, gt],
                                 ['Original', 'HeatMap', *lays, 'Predict', 'GT'],
                                 os.path.join(save_path, _class_, category, f'{img_id}'))


def is_all_same(tensor):
    if tensor.numel() == 0:  # 处理空张量
        return True
    return torch.all(tensor == tensor[0])


def overlay_mask_on_image_pil(image, mask, color=(139, 0, 0)):
    """
    使用 PIL 将二值掩膜应用到图片上，将值为 1 的位置涂成指定颜色。

    参数:
    - image: (224, 224, 3) 的 RGB 图片，值范围 [0, 255]
    - mask: (224, 224) 的 0-1 二值掩膜
    - color: (R, G, B) 元组，表示涂上的颜色，默认为大棕黄色 (139, 69, 19)
    """
    # 转换为 PIL 图像
    image_pil = Image.fromarray(image)
    image_array = np.array(image_pil)

    # 应用掩膜
    output_array = image_array.copy()
    output_array[(mask == 1) | (mask == 225)] = color

    # 转换回 PIL 图像
    output_image = Image.fromarray(output_array)
    return np.array(output_image)


def visual_total_online(encoder, bn, decoder, test_dataloader, _class_, epoch):
    pbse = '/root/autodl-tmp/work/RD4AD/327_multi'
    save_path = ''
    save_path = os.path.join(pbse, f'{epoch}_cls')
    if not os.path.exists(os.path.join(pbse, f'{epoch}_cls')):
        save_path = os.path.join(pbse, f'{epoch}_cls')
        os.mkdir(os.path.join(pbse, f'{epoch}_cls'))

    print(_class_)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(device)
    target_size = (256, 256)
    pattern = r'/(\w+)/(\d+)\.png$'
    with torch.no_grad():
        # img, gt, label, img_type, img_path
        idx = 0
        for img, _, label, _, img_path, gt_path in test_dataloader:
            # print(label,item())
            # print(img_path)
            # print(img_path)
            decoder.eval()
            bn.eval()
            idx += 1
            if label[0] == 0:
                continue
            img = img.to(device)
            inputs = encoder(img)
            # gt[gt > 0.5], gt[gt <= 0.5] = 1, 0
            print(gt_path)
            new_gt = np.array(Image.open(gt_path[0]).convert('L').resize(target_size))
            new_gt = new_gt / 255.0
            binary_img = (new_gt > 0.5).astype(np.uint8)
            gt = torch.from_numpy(binary_img)
            if is_all_same(gt):
                print(gt)
                print(gt_path)
                print(f'label:{label}')
                print('yes')
                continue
            # inputs = [i.detach().cpu() for i in inputs]
            print(f'gt:{gt.shape}')

            outputs = decoder(bn(inputs))
            inputs = [i.detach().cpu() for i in inputs]
            outputs = [i.detach().cpu() for i in outputs]
            match = re.search(pattern, img_path[0])
            if match:
                category = match.group(1)  # 提取 major_rust
                img_id = match.group(2)  # 提取 013
            else:
                category = '_default'
                img_id = f'{idx}'
            # gt = gt.cpu().numpy().astype(int)[0][0] * 255
            anomaly_map, amap_list = cal_anomaly_map(inputs, outputs, img.shape[-1], amap_mode='a')
            ori_img = np.array(Image.open(img_path[0]).resize(target_size).convert('RGB'))  # 224 224 3
            ano_map = min_max_norm(anomaly_map)

            ano_map = cvt2heatmap(ano_map * 255)
            anomaly_map = cv2.GaussianBlur(anomaly_map, (9, 9), 0)
            # print(img_path[0])
            # print(f'ori_img:{ori_img.shape}')
            ad_vis = show_cam_on_image(ori_img, ano_map)

            optimal_thresh, auc = find_optimal_threshold_roc(anomaly_map, gt)
            heat_map = []
            # print(f'ori_img:{ori_img.shape}')
            for map in amap_list:
                ano_map = min_max_norm(map)
                ano_map = cvt2heatmap(ano_map * 255)
                ad_vis = show_cam_on_image(ori_img, ano_map)
                heat_map.append(ad_vis)
            lays = [f'Layer{i + 1}_HeatMap' for i in range(len(heat_map))]
            binary_map = score_to_binary(anomaly_map, optimal_thresh)
            bms = []
            bms_name = [f'Layer{i + 1}_predict_new' for i in range(len(heat_map))]
            for map in amap_list:
                map = cv2.GaussianBlur(map, (9, 9), 0)
                optimal_thresh, auc = find_optimal_threshold_roc(map, gt)
                binary_map_ = score_to_binary(map, optimal_thresh)
                new_Predict = np.array(overlay_mask_on_image_pil(ori_img, binary_map_))
                bms.append(new_Predict)

            # gt = gt.cpu().numpy().astype(int)[0][0] * 255
            gt = gt.cpu().numpy()
            if not os.path.exists(os.path.join(save_path, _class_)):
                os.mkdir(os.path.join(save_path, _class_))
            if not os.path.exists(os.path.join(save_path, _class_, category)):
                os.mkdir(os.path.join(save_path, _class_, category))
            print(os.path.join(save_path, _class_, category, f'{img_id}'))
            print(f'gt:{gt.shape}')
            print(f'ori_img:{ori_img.shape}')
            print(f'ad_vis:{ad_vis.shape}')
            new_gt_ = overlay_mask_on_image_pil(ori_img, gt)
            new_Predict = overlay_mask_on_image_pil(ori_img, binary_map)
            visualize_image_list([ori_img, ad_vis, *heat_map, binary_map, gt, new_gt_, new_Predict, *bms],
                                 ['Original', 'HeatMap', *lays, 'Predict', 'GT', 'new_GT', 'new_predict', *bms_name],
                                 os.path.join(save_path, _class_, category, f'{img_id}'))


def visual_features_online(encoder, bn, decoder, test_dataloader, _class_, epoch):
    pbse = '/root/autodl-tmp/work/RD4AD/327_features'
    save_path = os.path.join(pbse, f'{epoch}_cls')  # 327_features/1_cls
    if not os.path.exists(os.path.join(pbse, f'{epoch}_cls')):
        save_path = os.path.join(pbse, f'{epoch}_cls')
        os.mkdir(os.path.join(pbse, f'{epoch}_cls'))
    save_path = os.path.join(save_path, _class_)
    if not os.path.exists(save_path):
        os.mkdir(save_path)

    print(_class_)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(device)
    target_size = (256, 256)
    pattern = r'/(\w+)/(\d+)\.png$'
    input_total_1 = []
    input_total_2 = []
    input_total_3 = []
    output_total_1 = []
    output_total_2 = []
    output_total_3 = []
    labels = []
    with torch.no_grad():
        # img, gt, label, img_type, img_path
        idx = 0
        for img, _, label, _, img_path, gt_path in test_dataloader:
            decoder.eval()
            bn.eval()
            idx += 1
            # if label[0] == 0:
            #     continue
            img = img.to(device)
            inputs = encoder(img)
            outputs = decoder(bn(inputs))
            inputs = [i.detach().cpu() for i in inputs]

            outputs = [i.detach().cpu() for i in outputs]  # 3 1 37 37

            labels.append(label.detach().cpu())  # 1
            input_total_1.append(inputs[0])
            input_total_2.append(inputs[1])
            input_total_3.append(inputs[2])
            output_total_1.append(outputs[0])
            output_total_2.append(outputs[1])
            output_total_3.append(outputs[2])
            continue
    input_total_1 = torch.stack(input_total_1)
    input_total_2 = torch.stack(input_total_2)
    input_total_3 = torch.stack(input_total_3)
    output_total_1 = torch.stack(output_total_1)
    output_total_2 = torch.stack(output_total_2)
    output_total_3 = torch.stack(output_total_3)
    labels = torch.stack(labels)
    input_total_1 = input_total_1.numpy()
    input_total_2 = input_total_2.numpy()
    input_total_3 = input_total_3.numpy()
    output_total_1 = output_total_1.numpy()

    output_total_2 = output_total_2.numpy()
    output_total_3 = output_total_3.numpy()

    labels = labels.numpy()
    np.save(os.path.join(save_path, f"input_total_{epoch}_{_class_}_1.npy"), input_total_1)
    np.save(os.path.join(save_path, f"input_total_{epoch}_{_class_}_2.npy"), input_total_2)
    np.save(os.path.join(save_path, f"input_total_{epoch}_{_class_}_3.npy"), input_total_3)
    np.save(os.path.join(save_path, f"output_total_{epoch}_{_class_}_1.npy"), output_total_1)
    np.save(os.path.join(save_path, f"output_total_{epoch}_{_class_}_2.npy"), output_total_2)
    np.save(os.path.join(save_path, f"output_total_{epoch}_{_class_}_3.npy"), output_total_3)
    np.save(os.path.join(save_path, f"labels_{epoch}_{_class_}.npy"), labels)
    print(f'保存成功')


def load_npy(_path):
    input_total, output_total, labels = None, None, None
    for nmp in os.listdir(_path):
        if os.path.isfile(os.path.join(_path, nmp)):
            if 'input' in nmp:
                input_total = np.load(os.path.join(_path, nmp))
            elif 'output' in nmp:
                output_total = np.load(os.path.join(_path, nmp))
            elif 'label' in nmp:
                labels = np.load(os.path.join(_path, nmp))
            else:
                raise '加载失败'
    return input_total, output_total, labels


def from_ckp_visual(cls_path):
    '''
    cls_path:'/root/autodl-tmp/work/RD4AD/327_features/cls'
    '''
    object_list = [f for f in os.listdir(cls_path)
                   if os.path.isdir(os.path.join(cls_path, f)) and not f.startswith('.')]
    total = []
    all_batch = []
    for _object in object_list:
        cur_object_path = os.path.join(cls_path, _object)
        cur_inputs, cur_outputs, cur_labels = load_npy(cur_object_path)
        all_batch.append(cur_inputs.shape[0])
        # bs,3,1,37,37 dim
        # bs 3 1 37 37 dim
        # bs
        total.append([_object, cur_inputs, cur_outputs, cur_labels])

    min_batch = min(20, all_batch)


import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import seaborn as sns


def visualize_vector_pairs(tuple_list, method='pca', path='./figures', filename='vector_space',
                           title="Feature Space Visualization"):
    """
    Visualize pairs of vectors from a list of tuples in a 2D feature space using PCA or t-SNE.

    Parameters:
        tuple_list (list): List of tuples, each containing (category: str, vector1: np.ndarray [bs, dim],
                           vector2: np.ndarray [bs, dim]).
        method (str): Dimensionality reduction method, either 'pca' or 'tsne'. Defaults to 'pca'.
        path (str): Directory path to save the figure. Defaults to './figures'.
        filename (str): Name of the saved figure file. Defaults to 'vector_space'.
        title (str): Figure title. Defaults to "Feature Space Visualization".

    Returns:
        None: Saves the visualization as a high-resolution PNG file.
    """
    # Validate input
    if not tuple_list or not all(len(t) == 3 for t in tuple_list):
        raise ValueError("Input must be a non-empty list of tuples (category, vector1, vector2).")

    # Extract dimensions and batch sizes
    bs_list = [t[1].shape[0] for t in tuple_list]
    dim = tuple_list[0][1].shape[1]
    if not all(t[1].shape == (bs, dim) and t[2].shape == (bs, dim) for t, bs in zip(tuple_list, bs_list)):
        raise ValueError("All vectors must have consistent shapes [bs, dim].")

    # Combine all vectors for dimensionality reduction
    all_vectors = []
    labels = []
    for category, v1, v2 in tuple_list:
        all_vectors.append(v1)  # vector1 (teacher)
        all_vectors.append(v2)  # vector2 (student)
        labels.extend([f"{category}_teacher"] * v1.shape[0])
        labels.extend([f"{category}_student"] * v2.shape[0])

    combined_vectors = np.vstack(all_vectors)  # Shape: (total_bs, dim)

    # Apply dimensionality reduction
    if method.lower() == 'pca':
        reducer = PCA(n_components=2, random_state=42)
        embedding = reducer.fit_transform(combined_vectors)
    elif method.lower() == 'tsne':
        reducer = TSNE(n_components=2, random_state=42, perplexity=min(30, len(combined_vectors) - 1))
        embedding = reducer.fit_transform(combined_vectors)
    else:
        raise ValueError("Method must be 'pca' or 'tsne'.")

    # Initialize figure with academic styling
    plt.figure(figsize=(10, 8), dpi=300)
    sns.set_style("whitegrid")  # Clean, grid-based style for academic papers

    # Define color palette and markers for each category
    categories = sorted(set(t[0] for t in tuple_list))
    colors = sns.color_palette("tab10", n_colors=len(categories))  # Professional color scheme
    markers = ['o', 's', 'D', '^', 'v', 'p']  # Different markers for categories (extend if needed)

    # Plot vectors for each category
    offset = 0
    for i, (category, v1, v2) in enumerate(tuple_list):
        bs = v1.shape[0]
        color = colors[i % len(colors)]
        marker = markers[i % len(markers)]

        # Plot vector1 (teacher)
        v1_2d = embedding[offset:offset + bs]
        plt.scatter(v1_2d[:, 0], v1_2d[:, 1], c=[color], s=50, alpha=0.6,
                    marker=marker, label=f"{category}_teacher", edgecolors='none')
        offset += bs

        # Plot vector2 (student)
        v2_2d = embedding[offset:offset + bs]
        plt.scatter(v2_2d[:, 0], v2_2d[:, 1], c=[color], s=50, alpha=0.6,
                    marker=marker, label=f"{category}_student", facecolors='none', edgecolors=color)
        offset += bs

    # Customize plot aesthetics
    plt.title(title, fontsize=14, pad=15, weight='bold')
    plt.xlabel(f"{method.upper()} Dimension 1", fontsize=12)
    plt.ylabel(f"{method.upper()} Dimension 2", fontsize=12)

    # Adjust legend
    handles, labels = plt.gca().get_legend_handles_labels()
    by_label = dict(zip(labels, handles))  # Remove duplicates
    plt.legend(by_label.values(), by_label.keys(), loc='upper right', fontsize=10,
               frameon=True, edgecolor='black', bbox_to_anchor=(1.15, 1.0), borderaxespad=0.)

    # Clean up plot borders
    plt.gca().spines['top'].set_visible(False)
    plt.gca().spines['right'].set_visible(False)
    plt.gca().spines['left'].set_color('gray')
    plt.gca().spines['bottom'].set_color('gray')
    plt.tick_params(axis='both', which='major', labelsize=10)

    # Save figure
    plt.savefig(f"{path}/{filename}.png", dpi=300, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()


def visual_feature_layer(data, min_batch, is_anomaly=False, layer=0):
    target = 1 if is_anomaly else 0
    ready_plot_list = []
    for _ob, ip, op, l in data:
        idx = np.where(l == target)
        ip_cur = ip[idx, layer, :, :, :, :].squeeze()  # bs 37 37
        op_cur = ip[idx, layer, :, :, :, :].squeeze()  # bs 37 37
        ip_cur = ip_cur.reshape(ip_cur.shape[0], -1, ip_cur.shape[-1])  # bs -1 dim
        op_cur = op_cur.reshape(op_cur.shape[0], -1, ip_cur.shape[-1])  # bs -1 dim
        ip_mean = np.mean(ip_cur, axis=1, keepdims=False)  # bs dim
        op_mean = np.mean(op_cur, axis=1, keepdims=False)  # bs dim
        ip_mean = ip_mean[:min(20, ip_mean.shape[0]), :]
        op_mean = op_mean[:min(20, op_mean.shape[0]), :]
        ready_plot_list.append((_ob, ip_mean, op_mean))
    visualize_vector_pairs(ready_plot_list)


# ip bs 3 1 37 37


if __name__ == '__main__':
    pass
# item_list = ['bracket_black', 'bracket_brown', 'bracket_white', 'connector', 'metal_plate', 'tubes']
# ckp_path = '/root/autodl-tmp/work/RD4AD/checkpoints'
# ckp_path += '/324_wres50_bracket_black_40_epoch.pth'
# save_path = '/root/autodl-tmp/work/RD4AD/324/40cls'
# visual_total(ckp_path, save_path, 'bracket_black')
# # setup_seed(111)
# # item_list = ['carpet', 'bottle', 'hazelnut', 'leather', 'cable', 'capsule', 'grid', 'pill',
# #              'transistor', 'metal_nut', 'screw','toothbrush', 'zipper', 'tile', 'wood']
# # for i in item_list:
# #     train(i)
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# ckp_path = ''
# encoder, bn = wide_resnet50_2(pretrained=True)
# encoder = encoder.to(device)
# bn = bn.to(device)
# encoder.eval()
# decoder = de_wide_resnet50_2(pretrained=False)
# decoder = decoder.to(device)
# checkpoint = torch.load(ckp_path, map_location=device)
# bn.load_state_dict(checkpoint['bn'])
# decoder.load_state_dict(checkpoint['decoder'])
# # print(f'encoder:{encoder}')
# # print(f'bn:{bn}')
# # print(f'de_wide_resnet50_2:{decoder}')
