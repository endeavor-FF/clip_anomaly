import cv2
import os
from utils import normalize
import numpy as np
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
from sklearn.preprocessing import MinMaxScaler, StandardScaler



def visualizer(pathes, anomaly_map, img_size, save_path, cls_name):
    for idx, path in enumerate(pathes):
        cls = path.split('/')[-2]
        filename = path.split('/')[-1]
        vis = cv2.cvtColor(cv2.resize(cv2.imread(path), (img_size, img_size)), cv2.COLOR_BGR2RGB)  # RGB
        mask = normalize(anomaly_map[idx])
        vis = apply_ad_scoremap(vis, mask)
        vis = cv2.cvtColor(vis, cv2.COLOR_RGB2BGR)  # BGR
        save_vis = os.path.join(save_path, 'imgs', cls_name[idx], cls)
        if not os.path.exists(save_vis):
            os.makedirs(save_vis)
        cv2.imwrite(os.path.join(save_vis, filename), vis)


def apply_ad_scoremap(image, scoremap, alpha=0.5):
    np_image = np.asarray(image, dtype=float)
    scoremap = (scoremap * 255).astype(np.uint8)
    scoremap = cv2.applyColorMap(scoremap, cv2.COLORMAP_JET)
    scoremap = cv2.cvtColor(scoremap, cv2.COLOR_BGR2RGB)
    return (alpha * np_image + (1 - alpha) * scoremap).astype(np.uint8)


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
        b0 = ax.scatter(B0_coord[0], B0_coord[1], marker='*', s=300,
                        edgecolor='black', linewidth=1, c='lime')
        b1 = ax.scatter(B1_coord[0], B1_coord[1], marker='*', s=300,
                        edgecolor='black', linewidth=1, c='orange')
        ax.set_title(f"UMAP 2D Projection (n_neighbors={n_neighbors})")
        plt.colorbar(scatter, ax=ax).set_label('Cluster Label')
        # 添加图例
        ax.legend(handles=[b0, b1], loc='upper right', title="Markers")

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
        gs = fig.add_gridspec(1, 2, width_ratios=[3, 1])  # 调整网格布局为1行2列

        # 热力图
        ax1 = fig.add_subplot(gs[0, 0])
        im = ax1.imshow(similarity_cube[:, :, 0], cmap='coolwarm',
                        vmin=0, vmax=1, origin='lower')
        plt.colorbar(im, ax=ax1).set_label(f'B0 {sim_type} Similarity')

        # 掩码叠加
        ax3 = fig.add_subplot(gs[0, 1])
        ax3.imshow(mask_vector, cmap='coolwarm',  # 使用与热力图相同的颜色映射
                   vmin=0, vmax=1,  # 限制值范围与热力图一致
                   origin='lower')
        ax3.set_title("Anomaly Mask Overlay")

    save_single_plot("similarity", plot_similarity, figsize=(18, 12))

    return 0
