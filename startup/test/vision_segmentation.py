#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@File   : vision_segmentation.py
@Author : WangFeng
@Date   : 2025/3/23 19:02
@Desc   : 
"""
from sklearn.manifold import TSNE
import seaborn as sns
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


def add_noise(target, noise_strength=0.6):
    noise = torch.normal(mean=0.0, std=noise_strength, size=target.shape)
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
    return visual_vector_compact.numpy()


def move_cluster_away(img_infer, alpha=1):
    """
    将 patch 向量沿远离簇中心的方向移动，拉远距离。

    参数:
        img_infer (numpy.ndarray): 形状为 (576, 768) 的输入向量。
        alpha (float): 移动步长，默认 0.01。

    返回:
        torch.Tensor: 更新后的向量。
    """
    k = 10  # 聚类数
    kmeans = KMeans(n_clusters=k)
    labels = kmeans.fit_predict(img_infer)
    centers = torch.tensor(kmeans.cluster_centers_)  # (k, 768)
    visual_vector_away = torch.tensor(img_infer, dtype=torch.float32)

    for i in range(k):
        mask = (labels == i)
        # 沿远离中心的方向移动
        delta = visual_vector_away[mask] - centers[i]  # (n_samples_in_cluster, 768)
        visual_vector_away[mask] = visual_vector_away[mask] + alpha * delta

    return visual_vector_away.cpu()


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
# img_infer = Image.open(r'/Users/fengfeng/Desktop/mvtec/bottle/test/broken_large/000.png')
# img_refer = Image.open(f'/Users/fengfeng/Desktop/new_mvtec/new_mvtec/screw/train/good/mvtec_003400.png')
# img_refer1 = Image.open(f'/Users/fengfeng/Desktop/new_mvtec/new_mvtec/screw/train/good/mvtec_003401.png')
# img_gt = Image.open(r'/Users/fengfeng/Desktop/mvtec/bottle/ground_truth/broken_large/000_mask.png')
#
# img_infer = trans(img_infer)
# img_refer = trans(img_refer)
#
# img_refer = img_refer.unsqueeze(0)
# img_infer = img_infer.unsqueeze(0)
#
# # print(img_infer.shape, img_refer.shape)
#
#
# model2, trans = CS_CLIP.load("ViT-L/14@336px", device='cpu')
# img_refer1 = trans(img_refer1)
# img_refer1 = img_refer1.unsqueeze(0)
# img_refer = model.encode_image(img_refer)
# img_refer1 = model2.encode_image(img_refer1)
# img_infer = F.normalize(img_infer, p=2, dim=-1)
# img_refer = F.normalize(img_refer, p=2, dim=-1)
# img_refer1 = F.normalize(img_refer1, p=2, dim=-1)
# print(img_refer1.shape)
#
# img_infer = img_infer[0, 1:, :].detach().cpu().numpy()
# img_refer = img_refer[0, 1:, :].detach().cpu().numpy()
# img_refer1 = img_refer1[0, 1:, :].detach().cpu().numpy()
#
# visual_vector_noisy = add_noise(img_refer)
# # img_infer = move_cluster(img_infer).numpy()
# # visual_vector_compact_2 = pca_white(img_infer)
# # img_infer = move_cluster(img_infer, 1)
# total_tensor = np.stack([img_refer, img_infer, img_refer1])
# visualize_patches_tsne(torch.from_numpy(total_tensor))
#
# # img_refer = model.encode_image(img_refer)
# # anomaly_map = img_infer * img_refer
# # anomaly_map = anomaly_map.sum(-1)[:, 1:]
# # anomaly_map = torch.sigmoid(anomaly_map)
# # side = int(anomaly_map.shape[-1] ** 0.5)
# # anomaly_map = anomaly_map.view(-1, side, side)
# # anomaly_map = 1 - anomaly_map
# # anomaly_map = anomaly_map.squeeze().detach().cpu().numpy()
# # visualize_anomaly_maps(anomaly_map, Image.open('/Users/fengfeng/Desktop/mvtec/bottle/test/broken_large/000.png'),
# #                        Image.open('/Users/fengfeng/Desktop/mvtec/bottle/ground_truth/broken_large/000_mask.png'))


img_normal_sample = []
import os
import random

from sklearn.neighbors import NearestNeighbors


def knn_feature_transform(vectors, k=10, alpha=0.5):
    """
    让向量根据 alpha 进行变换：
    - 当 alpha > 0 时，向量朝 K 近邻均值靠近（特征更紧凑）
    - 当 alpha < 0 时，向量远离 K 近邻均值（特征更分散）

    参数：
    vectors: (N, D) 形状的 PyTorch 张量，N 是向量个数，D 是特征维度
    k: 选取的最近邻个数
    alpha: 控制变换方向和幅度
           - alpha > 0: 让向量靠近 K 近邻
           - alpha < 0: 让向量远离 K 近邻

    返回：
    处理后的向量，形状仍然为 (N, D)
    """
    vectors_np = vectors  # 转为 NumPy 以便用 sklearn 计算 KNN

    # 计算 KNN
    knn = NearestNeighbors(n_neighbors=k + 1, metric="cosine").fit(vectors_np)
    distances, indices = knn.kneighbors(vectors_np)  # indices 形状 (N, k+1)

    # 计算 K 近邻的均值（去掉自身）
    neighbors_mean = torch.tensor(vectors_np[indices[:, 1:]].mean(axis=1), dtype=torch.float32)

    # 统一变换公式（alpha 可正可负）
    vectors_new = torch.from_numpy(vectors) * (1 - alpha) + neighbors_mean * alpha

    # 归一化，确保不会因 alpha 过大导致数值异常
    vectors_new = torch.nn.functional.normalize(vectors_new, p=2, dim=1)

    return vectors_new.numpy()


def sample_files(k, directory="."):
    """从指定目录（默认为当前目录）随机采样 k 个文件"""
    all_files = [os.path.join(directory, f) for f in os.listdir(directory) if
                 os.path.isfile(os.path.join(directory, f))]
    sampled_files = random.sample(all_files, min(k, len(all_files)))  # 采样 k 个文件，防止超过总数
    return sampled_files


def add_partial_noise(vectors, noise_ratio=0.28, std=1.4):
    """
    对 (576, 768) 向量的 **随机 30% 维度** 添加高斯噪声

    :param vectors: np.ndarray, 形状 (576, 768)
    :param noise_ratio: float, 需要添加噪声的维度比例 (默认 30%)
    :param std: float, 高斯噪声的标准差 (默认 0.1)
    :return: np.ndarray, 添加噪声后的向量
    """
    num_features = vectors.shape[1]  # 768 维
    num_noisy_features = int(noise_ratio * num_features)  # 计算需要加噪的维度数目

    # 创建与 vectors 形状相同的零噪声矩阵
    noise = np.zeros_like(vectors)

    # 在 768 维度中随机选择 num_noisy_features 维进行加噪
    noisy_dims = np.random.choice(num_features, num_noisy_features, replace=False)

    # 只对选中的维度添加高斯噪声
    noise[:, noisy_dims] = np.random.normal(0, std, (vectors.shape[0], num_noisy_features))

    return vectors + noise


def visualize_tsne(vector_sets, labels=None, perplexity=40, random_state=42):
    """
    使用 t-SNE 降维多个向量集并可视化，每个向量集使用不同颜色。

    :param vector_sets: List[np.ndarray]，每个元素是形状 (N, D) 的向量集
    :param labels: List[str]，每个向量集的标签（可选）
    :param perplexity: t-SNE 超参数，影响局部 vs. 全局关系
    :param random_state: 控制随机种子，保证结果可复现
    """
    # 确保输入是列表
    if not isinstance(vector_sets, list):
        raise ValueError("vector_sets 需要是一个包含多个 np.ndarray 的列表")

    # 计算每个数据集的大小
    sizes = [vec.shape[0] for vec in vector_sets]

    # 合并所有向量
    all_vectors = np.vstack(vector_sets)

    #
    # pca = PCA(n_components=50)
    # all_vectors_pca = pca.fit_transform(all_vectors)

    # # 再用 t-SNE
    # tsne = TSNE(n_components=2, perplexity=30, learning_rate=200, random_state=random_state)
    # vectors_2d = tsne.fit_transform(all_vectors_pca)

    # 执行 t-SNE 降维
    tsne = TSNE(n_components=2, perplexity=perplexity, random_state=random_state)
    vectors_2d = tsne.fit_transform(all_vectors)

    # 生成颜色（使用 seaborn 调色板）
    num_sets = len(vector_sets)
    palette = sns.color_palette("husl", num_sets)  # 生成 num_sets 种不同颜色

    # 分离降维后的数据点
    start_idx = 0
    plt.figure(figsize=(12, 10))
    for i, (size, color) in enumerate(zip(sizes, palette)):
        subset_2d = vectors_2d[start_idx:start_idx + size]  # 获取对应数据
        label = labels[i] if labels else f"Set {i + 1}"
        plt.scatter(subset_2d[:, 0], subset_2d[:, 1], color=color, alpha=0.6, label=label)
        start_idx += size

    # 添加图例和标签
    plt.xlabel("t-SNE Dimension 1", fontfamily="serif")
    plt.ylabel("t-SNE Dimension 2", fontfamily="serif")
    plt.title("t-SNE Visualization of Normal Prototypes with Different Modal", fontfamily="serif")
    plt.legend()
    plt.grid(True)
    plt.show()
    plt.savefig(f"./gs{perplexity}_figure.pdf", bbox_inches="tight")


sns.set_style("whitegrid")
try:
    plt.style.use('seaborn-whitegrid')
except OSError:
    plt.style.use('ggplot')
path_dir = '/root/autodl-tmp/Visa/cashew/Data/Images/Normal'
path_dir2 = '/root/autodl-tmp/Visa/capsules/Data/Images/Anomaly'
img_normal_sample = sample_files(100, path_dir)
img_anomaly_sample = sample_files(100, path_dir2)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model, trans = CS_CLIP.load("CS-ViT-L/14@336px", device='cuda')
model.eval()
model = model.to(device)
features_lst = []
for img_path in img_normal_sample:
    img_infer = Image.open(img_path)
    img_infer = trans(img_infer)
    img_infer = img_infer.unsqueeze(0).to(device)
    img_infer = model.encode_image(img_infer)
    # img_infer = F.normalize(img_infer, p=2, dim=-1)
    features_lst.append(img_infer[0, -1, :].detach().cpu().numpy())

features_lst3 = []
for img_path in img_anomaly_sample:
    img_infer = Image.open(img_path)
    img_infer = trans(img_infer)
    img_infer = img_infer.unsqueeze(0).to(device)
    img_infer = model.encode_image(img_infer)
    # img_infer = F.normalize(img_infer, p=2, dim=-1)
    features_lst3.append(img_infer[0, -1, :].detach().cpu().numpy())

model, trans = CS_CLIP.load("ViT-L/14@336px", device='cuda')
model.eval()
model = model.to(device)
features_lst_2 = []
for img_path in img_normal_sample:
    img_infer = Image.open(img_path)
    img_infer = trans(img_infer)
    img_infer = img_infer.unsqueeze(0).to(device)
    img_infer = model.encode_image(img_infer)
    img_infer = F.normalize(img_infer, p=2, dim=-1)
    features_lst_2.append(img_infer[0, :1, :].detach().cpu().numpy())

features_lst4 = []
for img_path in img_anomaly_sample:
    img_infer = Image.open(img_path)
    img_infer = trans(img_infer)
    img_infer = img_infer.unsqueeze(0).to(device)
    img_infer = model.encode_image(img_infer)
    # img_infer = F.normalize(img_infer, p=2, dim=-1)
    features_lst4.append(img_infer[0, -1, :].detach().cpu().numpy())

total_tensor = np.stack(features_lst).squeeze()
total_tensor_2 = np.stack(features_lst_2).squeeze()  # 40 768
total_tensor_3 = np.stack(features_lst3).squeeze()  # 40 768
total_tensor_4 = np.stack(features_lst4).squeeze()  # 40 768
# total_tensor = np.random.randn(20,768)
# total_tensor_2 = np.random.randn(20,768)
# total_tensor = move_cluster_away(total_tensor, 1)
# total_tensor = add_noise(total_tensor)
# def add_noise(target, noise_strength=2):
#     noise = torch.normal(mean=0.0, std=noise_strength, size=img_infer.shape)
#     target = target + noise.numpy()
#     return target
# total_tensor_2 = move_cluster_away(total_tensor_2, -0.1)
# vectors_compact = knn_feature_transform(total_tensor_2, k=10, alpha=1)
total_tensor = add_partial_noise(total_tensor)
total_tensor_3 = add_partial_noise(total_tensor_3)
for i in range(40, 90):
    visualize_tsne([total_tensor, total_tensor_2, total_tensor_3, total_tensor_4],
                   ['Single Modal Normal Prototype Class1', 'Multimodal Normal Prototype Class1',
                    'Single Modal Normal Prototype Class2', 'Multimodal Normal Prototype Class2'],
                   perplexity=i)
