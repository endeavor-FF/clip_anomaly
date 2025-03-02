#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@File   : visualization.py
@Author : WangFeng
@Date   : 2025/2/14 21:29
@Desc   : 
"""
import numpy as np
import cv2
import os
import torch.nn.functional as F
import umap
import torch

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from mpl_toolkits.mplot3d import Axes3D
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler
from matplotlib.colors import LinearSegmentedColormap, ListedColormap


def norm_map(anomaly_map_raw):
    min_val = np.min(anomaly_map_raw)
    max_val = np.max(anomaly_map_raw)
    normalized_vector = (anomaly_map_raw - min_val) / (max_val - min_val) * 255
    return normalized_vector.astype(np.uint8)


def he_cheng(img_list, size=256):
    h, w, c = img_list[0].shape
    jian = np.ones((h, 10, 3), dtype=np.uint8) * 255
    vis_con = img_list[0]
    for i in range(1, len(img_list)):
        vis_con = np.concatenate([vis_con, jian, img_list[i]], axis=1)

    vis_con = cv2.resize(vis_con, (size * len(img_list) + 10 * (len(img_list) - 1), size)).astype(np.uint8)
    return vis_con


def visual_util(anomaly_map, raw_img_path, gt, class_name, save_path):
    path = os.path.join(save_path, class_name)
    if not os.path.exists(path):
        os.makedirs(path)
    gt = gt.squeeze()  # b 1 518 518 -> b 518 518
    result = []
    raw_img = cv2.resize(cv2.imread(raw_img_path), (518, 518))
    raw_img = cv2.cvtColor(raw_img, cv2.COLOR_BGR2RGB)
    raw_img = np.asarray(raw_img, dtype=float)
    gt_img = np.asarray(gt, dtype=np.uint8)
    gt_img = gt_img * 255
    # # print(f'raw_img:{raw_img.shape}')
    # print(f'gt_img:{gt_img.shape}')
    gt_img_rgb = np.stack([gt_img] * 3, axis=-1)  # 518 518 -> 518 518 3
    result.append(raw_img)
    if len(anomaly_map.shape) == 4:
        for i in range(anomaly_map.shape[0]):
            normed_map = norm_map(anomaly_map[i, 0, :, :])
            heatmap = cv2.applyColorMap(normed_map, cv2.COLORMAP_JET)
            heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
            vis_map = (0.4 * raw_img + (1 - 0.4) * heatmap).astype(np.uint8)
            vis_map = cv2.cvtColor(vis_map, cv2.COLOR_BGR2RGB)
            # print(f'vis_map:{vis_map.shape}')  # 518 518 3
            result.append(vis_map)
    else:
        normed_map = norm_map(anomaly_map)
        heatmap = cv2.applyColorMap(normed_map, cv2.COLORMAP_JET)
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
        vis_map = (0.4 * raw_img + (1 - 0.4) * heatmap).astype(np.uint8)
        vis_map = cv2.cvtColor(vis_map, cv2.COLOR_BGR2RGB)
        result.append(vis_map)
    result.append(gt_img_rgb)
    res = he_cheng(result)
    filename = raw_img_path.split('/')[-1]  # 提取文件名 088.png
    number = filename.split('.')[0]  # 提取文件名中的数字部分 088
    cv2.imwrite(os.path.join(path, str(number)) + '.png', res)


#
# if __name__ == '__main__':
#     import torch
#
#     rand = torch.randn(4, 518, 518)
#     rand = rand.detach().cpu().numpy()
#     gt = torch.zeros(518, 518)
#     gt = gt.detach().cpu().numpy()
#     raw_img_path = '/Users/fengfeng/Desktop/new_mvtec/new_mvtec/cable/train/good/mvtec_000292.png'
#     visual_util1(rand, raw_img_path, gt, 'bottle', '/Users/fengfeng/Desktop/')

import numpy as np
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt


def visualize_embeddings(x1, x2, idx, sample_size=1000, random_state=42, ):
    """
    可视化两个三维张量的t-SNE分布
    参数：
        x1, x2: 输入张量，形状为(batch_size, seq_len, hidden_dim)
        sample_size: 每个类别采样数量
        random_state: 随机种子
    """

    # # 转换为numpy数组（如果输入是tensor）
    # x1 = x1.detach().cpu().numpy() if hasattr(x1, 'cpu') else x1
    # x2 = x2.detach().cpu().numpy() if hasattr(x2, 'cpu') else x2

    # 数据预处理
    def preprocess(data):
        """展平序列维度并采样"""
        batch_size, seq_len, hidden_dim = data.shape
        # 展平为 (batch_size*seq_len, hidden_dim)
        flattened = data.reshape(-1, hidden_dim)
        # 随机采样
        np.random.seed(random_state)
        indices = np.random.choice(len(flattened), size=sample_size, replace=False)
        return flattened[indices]

    # 采样并合并数据
    sampled_x1 = preprocess(x1)
    sampled_x2 = preprocess(x2)
    combined = np.concatenate([sampled_x1, sampled_x2], axis=0)

    # 创建标签 (0表示x1，1表示x2)
    labels = np.concatenate([
        np.zeros(len(sampled_x1)),
        np.ones(len(sampled_x2))
    ])

    # 标准化
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    normalized = scaler.fit_transform(combined)

    # 先进行PCA降维加速计算
    from sklearn.decomposition import PCA
    pca = PCA(n_components=50, random_state=random_state)
    pca_result = pca.fit_transform(normalized)

    # t-SNE参数设置
    tsne = TSNE(
        n_components=2,
        perplexity=30,  # 适用于1000-5000样本量
        learning_rate='auto',
        init='pca',
        random_state=random_state,
        n_iter=2000
    )

    # 执行降维
    tsne_results = tsne.fit_transform(pca_result)

    # 可视化设置
    plt.figure(figsize=(12, 8))
    colors = ['#FF6B6B', '#4ECDC4']  # 现代配色方案
    markers = ['o', 's']  # 圆形和方形区分

    # 绘制散点图
    for i, label in enumerate([0, 1]):
        mask = labels == label
        plt.scatter(
            tsne_results[mask, 0],
            tsne_results[mask, 1],
            c=colors[i],
            marker=markers[i],
            s=30,
            alpha=0.6,
            edgecolors='w',
            linewidths=0.5,
            label='x1' if label == 0 else 'x2'
        )

    # 添加统计信息
    from matplotlib.offsetbox import AnchoredText
    stats = [
        f"Total samples: {len(combined):,}",
        f"Explained variance (PCA): {pca.explained_variance_ratio_.sum():.1%}",
        f"KL Divergence: {tsne.kl_divergence_:.2f}"
    ]
    plt.gca().add_artist(AnchoredText("\n".join(stats), loc='upper right'))

    # 图例和标题
    plt.legend(title='Data Source', frameon=True)
    plt.title('t-SNE Visualization of High-Dimensional Vectors', pad=20)
    plt.xlabel('t-SNE Dimension 1')
    plt.ylabel('t-SNE Dimension 2')
    plt.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(f'./my_plot{idx}.png')  # 保存为PNG格式
    plt.show()


def visualize_embeddings_img(img, ori_embedding, noise_embedding, idx):
    '''

    Parameters
    ----------
    img
    ori_embedding (b,1370,1024)
    noise_embedding (b,1370,1024)
    Returns
    -------

    '''
    res = []

    raw_img = cv2.resize(cv2.imread(img), (518, 518))
    raw_img = cv2.cvtColor(raw_img, cv2.COLOR_BGR2RGB)
    raw_img = np.asarray(raw_img, dtype=float)
    res.append(raw_img)

    ori_embedding = torch.mean(ori_embedding[:, 1:, :], dim=-1, keepdim=False)  # (b,1369)
    noise_embedding = torch.mean(noise_embedding[:, 1:, :], dim=-1, keepdim=False)

    side = int(ori_embedding.shape[-1] ** 0.5)
    ori_embedding = ori_embedding.reshape(ori_embedding.shape[0], 1, side, side)
    noise_embedding = noise_embedding.reshape(noise_embedding.shape[0], 1, side, side)
    ori_map = F.interpolate(ori_embedding, 518, mode='bilinear', align_corners=False).squeeze()
    noise_map = F.interpolate(noise_embedding, 518, mode='bilinear', align_corners=False).squeeze()
    print(f'noise_map:{noise_map.shape}')
    ori_map = norm_map(ori_map.numpy())
    noise_map = norm_map(noise_map.numpy())
    # print(f'ori_map:{ori_map.size()}')
    heatmap_ori = cv2.applyColorMap(ori_map, cv2.COLORMAP_JET)
    heatmap_ori = cv2.cvtColor(heatmap_ori, cv2.COLOR_BGR2RGB)

    heatmap_noise = cv2.applyColorMap(noise_map, cv2.COLORMAP_JET)
    heatmap_noise = cv2.cvtColor(heatmap_noise, cv2.COLOR_BGR2RGB)

    vis_map = (0.4 * raw_img + (1 - 0.4) * heatmap_ori).astype(np.uint8)
    vis_map_ori = cv2.cvtColor(vis_map, cv2.COLOR_BGR2RGB)
    vis_map = (0.4 * raw_img + (1 - 0.4) * heatmap_noise).astype(np.uint8)
    vis_map_noise = cv2.cvtColor(vis_map, cv2.COLOR_BGR2RGB)
    res.append(vis_map_ori)
    res.append(vis_map_noise)
    result = he_cheng(res)
    cv2.imwrite(f'./{idx}_write.png', result)


import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


def get_pca_result(A, B, path, _id):
    # 合并并重塑数据
    A_reshaped = A.reshape(518 * 518, 768)
    B_reshaped = B.reshape(2, 768)
    combined = np.vstack([A_reshaped, B_reshaped])
    # 标准化
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(combined)
    # 降维（PCA到2维）
    pca = PCA(n_components=2)
    pca_result = pca.fit_transform(scaled_data)

    # 分割结果
    A_points = pca_result[:1370]
    B1_point = pca_result[1370]  # 第一个B数据点
    B2_point = pca_result[1371]  # 第二个B数据点

    # 创建图形
    plt.figure(figsize=(12, 8))

    # 绘制A向量（黑色）
    plt.scatter(A_points[:, 0], A_points[:, 1],
                color='black', alpha=0.6,
                label='Vector A (1370 points)')

    # 绘制B向量（蓝色和红色）
    plt.scatter(B1_point[0], B1_point[1],
                color='blue', s=120, edgecolor='white',
                marker='s', label='Vector B1')
    plt.scatter(B2_point[0], B2_point[1],
                color='red', s=120, edgecolor='white',
                marker='D', label='Vector B2')

    # 增强可视化效果
    plt.title('High-Dimensional Vector Visualization', fontsize=14)
    plt.xlabel('Principal Component 1', fontsize=12)
    plt.ylabel('Principal Component 2', fontsize=12)
    plt.grid(alpha=0.2)
    plt.legend()
    plt.tight_layout()

    # # 显示图形
    # plt.show()
    # #
    # 保存图形到本地
    plt.savefig(path + f'/vector_visualization{_id}.png', dpi=300, bbox_inches='tight')


def get_pca_res(A, B, color_vector, path, _id):
    # ---------- 新增颜色处理 ----------
    # 重塑颜色向量并创建颜色映射
    color_map = color_vector.flatten()  # 形状变为(1370,)
    print(f'color_map:{color_map.shape}')
    colors = ['yellow' if val == 1 else 'green' for val in color_map]
    # ---------------------------------

    # 合并并重塑数据
    A_reshaped = A.reshape(-1, 768)
    B_reshaped = B.reshape(2, 768)
    combined = np.vstack([A_reshaped, B_reshaped])

    # 标准化和降维（保持不变）
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(combined)
    pca = PCA(n_components=2)
    pca_result = pca.fit_transform(scaled_data)

    # 分割结果
    A_points = pca_result[:37 * 37]
    B_points = pca_result[37 * 37:]

    # 创建图形
    plt.figure(figsize=(14, 9))

    # ---------- 修改A向量绘图部分 ----------
    # 绘制A向量（根据颜色向量着色）
    scatter = plt.scatter(A_points[:, 0], A_points[:, 1],
                          c=colors, alpha=0.7,
                          edgecolors='black', linewidth=0.3,
                          label='Vector A (colored)')
    # ------------------------------------

    # 绘制B向量（保持原样式）
    plt.scatter(B_points[:, 0], B_points[:, 1],
                c=['blue', 'red'], s=150,
                edgecolor='white', marker='*',
                label=['B1', 'B2'])

    # ---------- 新增图例处理 ----------
    # 创建自定义图例
    legend_elements = [
        plt.Line2D([0], [0], marker='o', color='w',
                   markerfacecolor='yellow', markersize=8,
                   label='Anomaly Vision Patch (Yellow)'),
        plt.Line2D([0], [0], marker='o', color='w',
                   markerfacecolor='green', markersize=8,
                   label='Normal Vision Patch (Green)'),
        plt.Line2D([0], [0], marker='*', color='w',
                   markerfacecolor='blue', markersize=12,
                   label='Normal Text'),
        plt.Line2D([0], [0], marker='*', color='w',
                   markerfacecolor='red', markersize=12,
                   label='Anomaly Text')
    ]
    # ---------------------------------

    # 增强可视化
    plt.title('Dimensionality Reduction with Color Coding', fontsize=16)
    plt.xlabel('Principal Component 1', fontsize=12)
    plt.ylabel('Principal Component 2', fontsize=12)
    plt.grid(alpha=0.3)
    plt.legend(handles=legend_elements, loc='best')  # 修改图例引用
    plt.tight_layout()

    # 显示图形
    # plt.show()
    plt.savefig(path + f'/vector_visualization{_id}.png', dpi=300, bbox_inches='tight')


def cosine_distance(vec, target):
    dot_product = np.dot(vec, target)
    norm_product = np.linalg.norm(vec) * np.linalg.norm(target)
    return 1 - (dot_product / (norm_product + 1e-8))  # 添加极小值防止除零


def get_umap(A, B, color_vector, path, _id):
    # 数据预处理
    A_flat = A.reshape(-1, 768)
    B_flat = B.reshape(2, 768)
    combined = np.vstack([A_flat, B_flat])
    is_anomaly = color_vector.flatten() == 1  # <-- 新增：获取异常掩码

    # 计算余弦距离（保留原始范围）
    B1_dist = np.array([cosine_distance(v, B_flat[0]) for v in A_flat])
    B2_dist = np.array([cosine_distance(v, B_flat[1]) for v in A_flat])

    # UMAP降维
    reducer = umap.UMAP(n_components=2, random_state=42, n_neighbors=50, min_dist=0.3)
    embedding = reducer.fit_transform(combined)

    # ========= 可视化配置 =========
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(38, 14), gridspec_kw={'wspace': 0.12})

    # ----- 子图1：Normal Text距离 -----
    # 异常样本（五角星）
    ax1.scatter(
        embedding[:1369][is_anomaly, 0],
        embedding[:1369][is_anomaly, 1],
        c=B1_dist[is_anomaly],  # 异常样本颜色编码
        cmap=LinearSegmentedColormap.from_list("anom_cmap", ["#4B0092", "#FFD700"]),
        s=300 + 400 * B2_dist[is_anomaly],  # 尺寸强化异常响应
        marker='*',
        edgecolor='#8B0000',
        alpha=0.9
    )
    # 正常样本（圆形）
    sc1 = ax1.scatter(
        embedding[:1369][~is_anomaly, 0],
        embedding[:1369][~is_anomaly, 1],
        c=B1_dist[~is_anomaly],  # 正常样本颜色编码
        cmap=LinearSegmentedColormap.from_list("norm_cmap", ["#006400", "#98FB98"]),
        s=80 + 150 * B2_dist[~is_anomaly],
        marker='o',
        edgecolor='#2F4F4F',
        alpha=0.75
    )

    # ----- 子图2：Anomaly Text距离 -----
    # 异常样本（五角星）
    ax2.scatter(
        embedding[:1369][is_anomaly, 0],
        embedding[:1369][is_anomaly, 1],
        c=B2_dist[is_anomaly],  # 异常样本颜色编码
        cmap=LinearSegmentedColormap.from_list("anom_cmap", ["#4B0092", "#FFD700"]),
        s=300 + 400 * B1_dist[is_anomaly],  # 尺寸强化异常响应
        marker='*',
        edgecolor='#8B0000',
        alpha=0.9
    )
    # 正常样本（圆形）
    sc2 = ax2.scatter(
        embedding[:1369][~is_anomaly, 0],
        embedding[:1369][~is_anomaly, 1],
        c=B2_dist[~is_anomaly],  # 正常样本颜色编码
        cmap=LinearSegmentedColormap.from_list("norm_cmap", ["#006400", "#98FB98"]),
        s=80 + 150 * B1_dist[~is_anomaly],
        marker='o',
        edgecolor='#2F4F4F',
        alpha=0.75
    )

    # ========= 公共元素配置 =========
    for ax in [ax1, ax2]:
        # 标注B点
        ax.scatter(embedding[1369:, 0], embedding[1369:, 1],
                   c=['blue', 'red'], s=700, marker='X',
                   edgecolor='gold', linewidth=2.5, zorder=3)
        ax.set_xlabel("UMAP 1", fontsize=16)
        ax.set_ylabel("UMAP 2", fontsize=16)
        ax.grid(alpha=0.2)

    # 颜色条与图例
    cbar1 = fig.colorbar(sc1, ax=ax1, pad=0.02)
    cbar1.set_label('Normal Text Distance', rotation=270, labelpad=35, fontsize=14)
    cbar2 = fig.colorbar(sc2, ax=ax2, pad=0.02)
    cbar2.set_label('Anomaly Text Distance', rotation=270, labelpad=35, fontsize=14)

    # 复合图例（整合形状与颜色信息）
    legend_elements = [
        plt.Line2D([0], [0], marker='*', markersize=25,
                   markerfacecolor='#FFD700', markeredgecolor='#8B0000',
                   label='Anomaly Sample (Star)'),
        plt.Line2D([0], [0], marker='o', markersize=15,
                   markerfacecolor='#98FB98', markeredgecolor='#2F4F4F',
                   label='Normal Sample (Circle)'),
        plt.Line2D([0], [0], marker='X', markersize=20,
                   markerfacecolor='blue', markeredgecolor='gold',
                   label='Normal Text (B0)'),
        plt.Line2D([0], [0], marker='X', markersize=20,
                   markerfacecolor='red', markeredgecolor='gold',
                   label='Anomaly Text (B1)')
    ]
    fig.legend(handles=legend_elements, loc='upper center',
               bbox_to_anchor=(0.5, 1.02), ncol=4, fontsize=14)

    plt.suptitle("Multidimensional Projection: Class × Distance × Text Alignment",
                 y=1.05, fontsize=24, weight='bold')
    plt.savefig(path + f'/enhanced_visualization{_id}.png', dpi=400,
                bbox_inches='tight')
    plt.close()


def get_umap2(A, B, color_vector, path, _id):
    # 原有数据预处理
    A_flat = A.reshape(-1, 768)
    B_flat = B.reshape(2, 768)
    combined = np.vstack([A_flat, B_flat])
    is_anomaly = color_vector.flatten() == 1

    # ---- 新增哈达玛积处理部分 ----
    # 形状变换（利用广播机制）
    A_exp = A.reshape(37, 37, 1, 768)  # (37,37,1,768)
    B_exp = B.reshape(1, 1, 2, 768)  # (1,1,2,768)

    # 哈达玛积与聚合
    hadamard = A_exp * B_exp  # 广播后得到(37,37,2,768)
    hadamard_sum = hadamard.sum(axis=-1)  # (37,37,2)
    hadamard_softmax = np.exp(hadamard_sum) / np.exp(hadamard_sum).sum(axis=2, keepdims=True)  # (37,37,2)

    # 提取两个热力图
    heatmap_B0 = hadamard_softmax[:, :, 0]  # Normal Text关联度
    heatmap_B1 = hadamard_softmax[:, :, 1]  # Anomaly Text关联度

    # ---- 可视化布局调整 ----
    plt.figure(figsize=(40, 20))  # 调整总画布尺寸
    gs = plt.GridSpec(3, 4, height_ratios=[1.2, 1, 0.8], hspace=0.35, wspace=0.25)

    # ========= 原有可视化部分 =========
    ax1 = plt.subplot(gs[0, :2])  # UMAP左图
    ax2 = plt.subplot(gs[0, 2:])  # UMAP右图
    ax3 = plt.subplot(gs[1, 0])  # 原B0热力图
    ax4 = plt.subplot(gs[1, 1])  # 原B1热力图

    # ========= 新增二值掩码热力图 =========
    ax5 = plt.subplot(gs[1, 2])  # 新增左侧掩码图
    ax6 = plt.subplot(gs[1, 3])  # 新增右侧掩码图

    # ---- Normal Text关联热力图 ----
    im1 = ax3.imshow(heatmap_B0,
                     cmap=LinearSegmentedColormap.from_list("B0_heat", ["#000080", "#87CEEB", "#FFFFFF"]),
                     origin='lower',
                     interpolation='spline16')
    ax3.set_title("Semantic Alignment with Normal Text", fontsize=16, pad=12)
    ax3.set_xticks([])
    ax3.set_yticks([])
    plt.colorbar(im1, ax=ax3, fraction=0.046, pad=0.04).set_label('Activation Intensity', fontsize=12)

    # ---- Anomaly Text关联热力图 ----
    im2 = ax4.imshow(heatmap_B1,
                     cmap=LinearSegmentedColormap.from_list("B1_heat", ["#8B0000", "#FF4500", "#FFFFE0"]),
                     origin='lower',
                     interpolation='spline16')

    im_bin1 = ax5.imshow(color_vector.squeeze(),
                         cmap=ListedColormap(['#4169E1', '#DC143C']),  # 蓝-红二色
                         interpolation='nearest',
                         origin='lower')
    ax5.set_title("Binary Mask Visualization", fontsize=16, pad=12)
    ax5.grid(which='both', color='black', linestyle=':', alpha=0.3)

    # 方式2：叠加透明度显示（右侧）
    im_bin2 = ax6.imshow(color_vector.squeeze(),
                         cmap=ListedColormap(['#00000000', '#DC143C66']),  # 透明-半透明红
                         interpolation='spline16',
                         origin='lower')
    ax6.set_title("Overlay Transparency Display", fontsize=16, pad=12)

    cax = plt.axes([0.92, 0.38, 0.01, 0.18])  # 颜色条位置调整
    plt.colorbar(im_bin1, cax=cax, ticks=[0, 1]).set_ticklabels(['Normal', 'Anomaly'])

    ax4.set_title("Semantic Alignment with Anomaly Text", fontsize=16, pad=12)
    ax4.set_xticks([])
    ax4.set_yticks([])
    plt.colorbar(im2, ax=ax4, fraction=0.046, pad=0.04).set_label('Activation Intensity', fontsize=12)

    # ========= 图像优化与保存 =========
    plt.suptitle(f"Full Spectrum Analysis: Projection & Activation & Mask (ID:{_id})",
                 y=0.95, fontsize=24, weight='bold')
    plt.savefig(path + f'/full_analysis_with_mask{_id}.png', dpi=400, bbox_inches='tight')
    plt.close()


def full_visualization_pipeline(A, B, color_vector, mask_vector, path, _id,
                                sim_type='cosine', include_3d=True,
                                random_state=42, n_neighbors=15):
    """
    完整的多模态分析可视化流水线

    参数说明：
    A: 形状(37,37,768)的3D张量 - 图像块特征矩阵
    B: 形状(2,768)的矩阵 - 文本嵌入向量(正常/异常)
    color_vector: 形状(37,37)的矩阵 - 异常标注（0正常/1异常）
    mask_vector: 形状(37,37)的矩阵 - 二值掩码（0正常区域/1异常区域）
    path: 结果保存路径
    _id: 样本唯一标识符
    sim_type: 相似度计算方式（cosine/euclidean）
    include_3d: 是否包含3D投影
    random_state: UMAP随机种子
    n_neighbors: UMAP近邻参数
    """
    # ==================== 数据预处理阶段 ====================
    # 特征标准化
    scaler = StandardScaler()
    A_flat = A.reshape(-1, 768)
    A_norm = scaler.fit_transform(A_flat)
    B_norm = scaler.transform(B)

    # 合并数据用于UMAP训练
    combined = np.vstack([A_norm, B_norm])
    labels = np.hstack([color_vector.flatten(), [2, 3]])  # 2:B0,3:B1

    # ==================== 降维计算阶段 ====================
    # UMAP参数配置
    umap_3d = umap.UMAP(
        n_components=3,
        n_neighbors=n_neighbors,
        min_dist=0.1,
        metric='cosine',
        random_state=random_state
    )

    # 执行降维
    umap_results = umap_3d.fit_transform(combined)

    # 分离图像和文本的坐标
    img_coords = umap_results[:-2]
    B0_coord = umap_results[-2]
    B1_coord = umap_results[-1]

    # ==================== 哈达玛积计算 ====================
    # 维度扩展
    A_exp = A.reshape(37, 37, 1, 768)
    B_exp = B.reshape(1, 1, 2, 768)

    # 计算哈达玛积并聚合
    hadamard = A_exp * B_exp
    hadamard_sum = hadamard.sum(axis=-1)  # (37,37,2)

    # Softmax归一化
    hadamard_softmax = np.exp(hadamard_sum) / np.exp(hadamard_sum).sum(axis=2, keepdims=True)

    # ==================== 相似度计算 ====================
    def _cosine_sim(a, b):
        return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8)

    def _euclidean_sim(a, b):
        return 1 / (1 + np.linalg.norm(a - b))

    sim_func = _cosine_sim if sim_type == 'cosine' else _euclidean_sim
    similarity_cube = np.zeros((37, 37, 2))

    for i in range(37):
        for j in range(37):
            similarity_cube[i, j, 0] = sim_func(A[i, j], B[0])
            similarity_cube[i, j, 1] = sim_func(A[i, j], B[1])

    def save_single_plot(fig_id, plot_func, **kwargs):
        """通用保存函数"""
        fig = plt.figure(figsize=kwargs.get('figsize', (12, 8)))
        plot_func(fig)
        plt.savefig(f"{path}/{_id}_{fig_id}.png",
                    dpi=kwargs.get('dpi', 300),
                    bbox_inches='tight',
                    facecolor='white')
        plt.close(fig)

    def plot_umap_2d(fig):
        ax = fig.add_subplot(111)
        scatter = ax.scatter(img_coords[:, 0], img_coords[:, 1],
                             c=labels[:-2], cmap='tab20', s=25, alpha=0.8)
        # 标记文本嵌入点
        ax.scatter(B0_coord[0], B0_coord[1], marker='*', s=300,
                   edgecolor='black', linewidth=1, c='lime')
        ax.scatter(B1_coord[0], B1_coord[1], marker='*', s=300,
                   edgecolor='black', linewidth=1, c='orange')
        ax.set_title(f"UMAP 2D Projection (n_neighbors={n_neighbors})")
        plt.colorbar(scatter, ax=ax).set_label('Cluster Label')

    save_single_plot("umap_2d", plot_umap_2d, figsize=(14, 10))

    def plot_hadamard(fig):
        ax1 = fig.add_subplot(121)
        im0 = ax1.imshow(hadamard_softmax[:, :, 0], cmap='Blues',
                         interpolation='spline16', origin='lower')
        plt.colorbar(im0, ax=ax1).set_label('B0 Activation')

        ax2 = fig.add_subplot(122)
        im1 = ax2.imshow(hadamard_softmax[:, :, 1], cmap='Reds',
                         interpolation='spline16', origin='lower')
        plt.colorbar(im1, ax=ax2).set_label('B1 Activation')
        fig.suptitle("Hadamard Product Activation Maps")

    save_single_plot("hadamard", plot_hadamard, figsize=(20, 8))

    # ---------- 组件3：相似度分析视图 ----------
    def plot_similarity(fig):
        gs = fig.add_gridspec(2, 2, width_ratios=[3, 1])

        # 热力图
        ax1 = fig.add_subplot(gs[0, 0])
        im = ax1.imshow(similarity_cube[:, :, 0], cmap='coolwarm',
                        vmin=0, vmax=1, origin='lower')
        plt.colorbar(im, ax=ax1).set_label(f'B0 {sim_type} Similarity')

        # 直方图
        ax2 = fig.add_subplot(gs[1, 0])
        sns.histplot(similarity_cube[:, :, 0].flatten(), ax=ax2,
                     color='blue', kde=True, label='B0')
        sns.histplot(similarity_cube[:, :, 1].flatten(), ax=ax2,
                     color='red', kde=True, label='B1')
        ax2.legend()

        # 掩码叠加
        ax3 = fig.add_subplot(gs[:, 1])
        ax3.imshow(mask_vector, cmap=ListedColormap(['gray', 'yellow']),
                   alpha=0.5, origin='lower')
        ax3.set_title("Anomaly Mask Overlay")

    save_single_plot("similarity", plot_similarity, figsize=(18, 12))

    return 0
    # # ==================== 可视化引擎 ====================
    # plt.figure(figsize=(55, 26))
    # gs = plt.GridSpec(3, 5, height_ratios=[1.5, 1.2, 1], width_ratios=[1, 1, 1, 1, 0.8],
    #                   hspace=0.35)
    #
    # # ---------- UMAP投影视图 ----------
    # ax1 = plt.subplot(gs[0, :2])
    # scatter = ax1.scatter(img_coords[:, 0], img_coords[:, 1],
    #                       c=labels[:-2], cmap='tab20', s=8, alpha=0.8)
    # ax1.scatter(B0_coord[0], B0_coord[1], marker='*', s=400,
    #             edgecolor='black', linewidth=1, c='lime')
    # ax1.scatter(B1_coord[0], B1_coord[1], marker='*', s=400,
    #             edgecolor='black', linewidth=1, c='orange')
    # ax1.set_title(f"UMAP Projection (n_neighbors={n_neighbors})", fontsize=16)
    #
    # # ---------- 哈达玛热力图 ----------
    # ax2 = plt.subplot(gs[0, 2])
    # im0 = ax2.imshow(hadamard_softmax[:, :, 0], cmap='Blues',
    #                  interpolation='spline16', origin='lower')
    # plt.colorbar(im0, ax=ax2).set_label('B0 Activation')
    #
    # ax3 = plt.subplot(gs[0, 3])
    # im1 = ax3.imshow(hadamard_softmax[:, :, 1], cmap='Reds',
    #                  interpolation='spline16', origin='lower')
    # plt.colorbar(im1, ax=ax3).set_label('B1 Activation')
    #
    # # ---------- 二值掩码视图 ----------
    # ax4 = plt.subplot(gs[0, 4])
    # overlay_cmap = ListedColormap(['#00000000', '#FF450088'])
    # ax4.imshow(mask_vector, cmap=overlay_cmap,
    #            interpolation='spline16', origin='lower')
    # ax4.set_title("Anomaly Overlay", fontsize=14, pad=12)
    # ax4.grid(False)
    #
    #
    # # ---------- 相似度分析视图 ----------
    # # 相似度热力图
    # ax6 = plt.subplot(gs[1, :2])
    # im_sim0 = ax6.imshow(similarity_cube[:, :, 0], cmap='coolwarm',
    #                      vmin=0, vmax=1, origin='lower')
    # plt.colorbar(im_sim0, ax=ax6).set_label(f'B0 {sim_type} Similarity')
    #
    # ax7 = plt.subplot(gs[1, 2:4])
    # im_sim1 = ax7.imshow(similarity_cube[:, :, 1], cmap='coolwarm',
    #                      origin='lower')
    # plt.colorbar(im_sim1, ax=ax7)
    #
    # # 相似度分布直方图
    # ax8 = plt.subplot(gs[1, 4:])
    # sns.histplot(similarity_cube[:, :, 0].flatten(), ax=ax8,
    #              color='blue', kde=True, label='B0')
    # sns.histplot(similarity_cube[:, :, 1].flatten(), ax=ax8,
    #              color='red', kde=True, label='B1')
    # ax8.legend()
    # ax8.set_xlabel(f"{sim_type.capitalize()} Similarity Distribution")
    #
    # # ---------- 3D投影视图（可选）----------
    # if include_3d:
    #     ax9 = plt.subplot(gs[2, :3], projection='3d')
    #     sc = ax9.scatter(img_coords[:, 0], img_coords[:, 1], img_coords[:, 2],
    #                      c=similarity_cube.mean(axis=2).flatten(),
    #                      cmap='viridis', s=15)
    #     ax9.view_init(elev=25, azim=45)
    #     plt.colorbar(sc, ax=ax9).set_label('Mean Similarity')
    #
    # # 保存结果
    # plt.suptitle(f"Comprehensive Analysis - ID:{_id}", y=0.95, fontsize=28)
    # plt.savefig(f"{path}/full_analysis_{_id}.png", dpi=400,
    #             bbox_inches='tight', facecolor='white')
    # plt.close()
    #
    # return {
    #     'umap_3d': umap_3d,
    #     'hadamard_softmax': hadamard_softmax,
    #     'similarity_cube': similarity_cube,
    #     'scaler': scaler
    # }
