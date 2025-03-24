#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@File   : vision_segmentation.py
@Author : WangFeng
@Date   : 2025/3/23 19:02
@Desc   : 
"""
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import torch
import torch.nn.functional as F
import numpy as np
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
import torch.nn as nn
import startup.ori_clip_model_resnet as CS_CLIP
from startup.ori_clip_model_resnet import Attention
import torch
from typing import List
import torchvision.transforms as transforms
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np


def visualize_patches_tsne(visual_vectors, n_representative=100, save_path='tsne_visualization.pdf'):
    """
    使用 t-SNE 可视化 4 个图片的代表性 patch。

    参数:
        visual_vectors (torch.Tensor): 形状为 (4, 576, 768) 的输入张量。
        n_representative (int): 每张图片保留的代表性 patch 数量，默认为 16。
        save_path (str): 保存可视化图的路径，默认为 'tsne_visualization.pdf'。

    返回:
        None: 直接显示并保存 matplotlib 图像。
    """
    # 检查输入形状
    # assert visual_vectors.shape == (4, 576, 768), "输入形状必须为 (4, 576, 768)"

    # 1. 削减 patch 数量到 n_representative 个代表性 patch
    representative_patches = []
    for i in range(visual_vectors.shape[0]):
        kmeans = KMeans(n_clusters=n_representative, random_state=42)
        patches = visual_vectors[i].numpy()  # (576, 768)
        kmeans.fit(patches)
        centroids = kmeans.cluster_centers_  # (n_representative, 768)
        representative_patches.append(centroids)
    representative_patches = np.stack(representative_patches)  # (4, n_representative, 768)

    # 2. 重塑为 (4 * n_representative, 768) 以供 t-SNE 使用
    data_for_tsne = representative_patches.reshape(-1, 768)  # (4 * n_representative, 768)

    # 3. 使用 t-SNE 降维到 2D
    tsne = TSNE(n_components=2, random_state=42, perplexity=10)
    tsne_results = tsne.fit_transform(data_for_tsne)  # (4 * n_representative, 2)

    # 4. 可视化
    plt.figure(figsize=(8, 6))
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']  # 蓝色、橙色、绿色、红色
    labels = ['Image 1', 'Image 2', 'Image 3', 'Image 4']

    for i in range(visual_vectors.shape[0]):
        start_idx = i * n_representative
        end_idx = (i + 1) * n_representative
        plt.scatter(
            tsne_results[start_idx:end_idx, 0],
            tsne_results[start_idx:end_idx, 1],
            c=colors[i],
            label=labels[i],
            s=50,
            alpha=0.7,
            edgecolors='w',
        )

    # 设置标题、轴标签和图例
    plt.title('t-SNE Visualization of Representative Patches from Four Images', fontsize=14, pad=10)
    plt.xlabel('t-SNE Dimension 1', fontsize=12)
    plt.ylabel('t-SNE Dimension 2', fontsize=12)
    plt.legend(fontsize=10, loc='best', frameon=True, edgecolor='black')

    # 添加网格
    plt.grid(True, linestyle='--', alpha=0.5)

    # 调整布局并保存
    plt.tight_layout()
    plt.savefig(save_path, format='pdf', dpi=300, bbox_inches='tight')
    plt.show()


def visualize_anomaly_maps(prob_map, original_img, gt_mask):
    """
    可视化异常概率图、原图和真实异常掩膜，横向排列

    参数:
    - prob_map: 异常概率图 (H, W) 或 (H, W, 1)，值在 [0, 1]
    - original_img: 原图 (H, W, 3)，RGB 格式
    - gt_mask: 真实异常掩膜 (H, W)，二值图 (0 或 1)
    """
    # 创建 1x3 的子图布局
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # 1. 异常概率图
    im1 = axes[0].imshow(prob_map, cmap='jet', vmin=0, vmax=1)
    axes[0].set_title("Anomaly Probability Map", fontsize=12, pad=10)
    axes[0].axis("off")
    plt.colorbar(im1, ax=axes[0], fraction=0.046, pad=0.04)  # 添加颜色条

    # 2. 原图
    axes[1].imshow(original_img)
    axes[1].set_title("Original Image", fontsize=12, pad=10)
    axes[1].axis("off")

    # 3. 真实异常掩膜
    im3 = axes[2].imshow(gt_mask, cmap='gray', vmin=0, vmax=1)
    axes[2].set_title("Ground Truth Mask", fontsize=12, pad=10)
    axes[2].axis("off")
    plt.colorbar(im3, ax=axes[2], fraction=0.046, pad=0.04)  # 添加颜色条

    # 调整布局
    plt.tight_layout()
    plt.show()


def add_noise(target, noise_strength=2):
    noise = torch.normal(mean=0.0, std=noise_strength, size=img_infer.shape)
    target = target + noise.numpy()
    return target


def move_cluster(img_infer, alpha=0.01):
    k = 10  # 聚类数
    kmeans = KMeans(n_clusters=k)
    labels = kmeans.fit_predict(img_infer)
    centers = torch.tensor(kmeans.cluster_centers_)  # (k, 768)
    visual_vector_compact = torch.tensor(img_infer)
    for i in range(k):
        mask = (labels == i)
        visual_vector_compact[mask] = (1 - alpha) * visual_vector_compact[mask] + alpha * centers[i]
    return visual_vector_compact


def pca_white(patch_features):


    # 组合归一化
    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(patch_features)

    # 伪白化实现（保持维度）
    epsilon = 1e-6
    cov = np.cov(scaled_features, rowvar=False)
    U, S, _ = np.linalg.svd(cov)
    whitened = np.dot(scaled_features, U / np.sqrt(S + epsilon))
    return whitened


def knn_smooth(features, k=5):
    """让每个 patch 特征向最近 k 个邻居靠近"""
    features = torch.from_numpy(features)
    similarities = torch.matmul(features, features.T)  # 计算余弦相似度
    _, knn_indices = torch.topk(similarities, k, dim=-1)  # 找最近的 K 个邻居

    smoothed_features = torch.zeros_like(features)
    for i in range(features.shape[0]):
        smoothed_features[i] = features[knn_indices[i]].mean(dim=0)

    return smoothed_features.numpy()


image_size = 336
target_trans = transforms.Compose([
    transforms.Resize((image_size, image_size)),
    transforms.CenterCrop(image_size),
    transforms.ToTensor()
])
img_infer = Image.open(r'/Users/fengfeng/Desktop/mvtec/bottle/test/broken_large/000.png')
img_refer = Image.open(f'/Users/fengfeng/Desktop/new_mvtec/new_mvtec/screw/train/good/mvtec_003400.png')
img_refer1 = Image.open(f'/Users/fengfeng/Desktop/new_mvtec/new_mvtec/screw/train/good/mvtec_003401.png')
img_gt = Image.open(r'/Users/fengfeng/Desktop/mvtec/bottle/ground_truth/broken_large/000_mask.png')
model, trans = CS_CLIP.load("CS-ViT-L/14@336px", device='cpu')
model.eval()
img_infer = trans(img_infer)
img_refer = trans(img_refer)

img_refer = img_refer.unsqueeze(0)
img_infer = img_infer.unsqueeze(0)

# print(img_infer.shape, img_refer.shape)


img_infer = model.encode_image(img_infer)
model2, trans = CS_CLIP.load("ViT-L/14@336px", device='cpu')
img_refer1 = trans(img_refer1)
img_refer1 = img_refer1.unsqueeze(0)
img_refer = model.encode_image(img_refer)
img_refer1 = model2.encode_image(img_refer1)
img_infer = F.normalize(img_infer, p=2, dim=-1)
img_refer = F.normalize(img_refer, p=2, dim=-1)
img_refer1 = F.normalize(img_refer1, p=2, dim=-1)
print(img_refer1.shape)



img_infer = img_infer[0, 1:, :].detach().cpu().numpy()
img_refer = img_refer[0, 1:, :].detach().cpu().numpy()
img_refer1 = img_refer1[0, 1:, :].detach().cpu().numpy()

visual_vector_noisy = add_noise(img_refer)
# img_infer = move_cluster(img_infer).numpy()
# visual_vector_compact_2 = pca_white(img_infer)
# img_infer = move_cluster(img_infer, 1)
total_tensor = np.stack([img_refer, img_infer, img_refer1])
visualize_patches_tsne(torch.from_numpy(total_tensor))

# img_refer = model.encode_image(img_refer)
# anomaly_map = img_infer * img_refer
# anomaly_map = anomaly_map.sum(-1)[:, 1:]
# anomaly_map = torch.sigmoid(anomaly_map)
# side = int(anomaly_map.shape[-1] ** 0.5)
# anomaly_map = anomaly_map.view(-1, side, side)
# anomaly_map = 1 - anomaly_map
# anomaly_map = anomaly_map.squeeze().detach().cpu().numpy()
# visualize_anomaly_maps(anomaly_map, Image.open('/Users/fengfeng/Desktop/mvtec/bottle/test/broken_large/000.png'),
#                        Image.open('/Users/fengfeng/Desktop/mvtec/bottle/ground_truth/broken_large/000_mask.png'))
