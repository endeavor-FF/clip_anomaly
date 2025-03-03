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


import os


def full_visualization_pipeline(A, B, color_vector, mask_vector, path, _id, path_name,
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

    # ==================== 哈达玛积计算 ====================
    # 维度扩展
    path_name = str(path_name)
    path_name_lst = path_name.split('/')
    pathh = '-'.join(path_name_lst[-5:])
    path += pathh
    path_str = path.split('.')[0]
    if not os.path.exists(path_str):
        os.mkdir(path_str)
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
    visualize_feature_space(A.reshape(-1, 768), B, color_vector.flatten(), path_str, _id)

    def save_single_plot(fig_id, plot_func, **kwargs):
        """通用保存函数"""
        fig = plt.figure(figsize=kwargs.get('figsize', (12, 8)))
        plot_func(fig)
        plt.savefig(f"{path_str}/{_id}_{fig_id}.png",
                    dpi=kwargs.get('dpi', 300),
                    bbox_inches='tight',
                    facecolor='white')
        plt.close(fig)

    def plot_hadamard(fig):
        ax1 = fig.add_subplot(121)
        im0 = ax1.imshow(hadamard_softmax[:, :, 0], cmap='Blues',
                         interpolation='spline16', origin='lower')
        plt.colorbar(im0, ax=ax1).set_label('Normal Activation')

        ax2 = fig.add_subplot(122)
        im1 = ax2.imshow(hadamard_softmax[:, :, 1], cmap='Reds',
                         interpolation='spline16', origin='lower')
        plt.colorbar(im1, ax=ax2).set_label('Anomaly Activation')
        fig.suptitle("Hadamard Product Activation Maps")

    save_single_plot("hadamard", plot_hadamard, figsize=(20, 8))

    # ---------- 组件3：相似度分析视图 ----------
    def plot_similarity(fig):
        # gs = fig.add_gridspec(1, 2, width_ratios=[1, 1])  # 调整网格布局为1行2列

        # 热力图
        ax1 = fig.add_subplot(121)
        im = ax1.imshow(similarity_cube[:, :, 1], cmap='coolwarm',
                        vmin=0, vmax=1, origin='lower')
        plt.colorbar(im, ax=ax1).set_label(f'Anomaly Text {sim_type} Similarity')

        # 掩码叠加
        ax3 = fig.add_subplot(122)
        ax3.imshow(mask_vector, cmap='coolwarm',  # 使用与热力图相同的颜色映射
                   vmin=0, vmax=1,  # 限制值范围与热力图一致
                   origin='lower')
        ax3.set_title("Anomaly True Mask")

    save_single_plot("similarity", plot_similarity, figsize=(20, 8))

    return 0


import numpy as np
import matplotlib.pyplot as plt
import umap
from sklearn.metrics.pairwise import cosine_similarity


def visualize_feature_space(A, B, color_vector, path, _id, title="Multimodal Vector Space"):
    """
    可视化 A 向量和 B 向量在特征空间中的分布。

    参数:
        A (np.ndarray): 形状为 (1369, 768) 的图像块特征矩阵。
        B (np.ndarray): 形状为 (2, 768) 的文本嵌入向量矩阵。
        color_vector (np.ndarray): 形状为 (1369,) 的异常标注矩阵（0 正常，1 异常）。
        title (str): 图的标题，默认为 "Feature Space Visualization"。
    """
    # 合并 A 和 B 用于降维
    combined = np.vstack((A, B))

    # 使用 UMAP 降维到 2D
    reducer = umap.UMAP(random_state=42)
    embedding = reducer.fit_transform(combined)

    # 分离降维后的 A 和 B
    A_2d = embedding[:A.shape[0], :]
    B_2d = embedding[A.shape[0]:, :]

    # 设置画布大小
    plt.figure(figsize=(12, 8))

    # 绘制 A 向量的数据点
    plt.scatter(A_2d[color_vector == 0, 0], A_2d[color_vector == 0, 1],
                c='lightgreen', s=50, alpha=0.8, label='Normal Patch Feature')
    plt.scatter(A_2d[color_vector == 1, 0], A_2d[color_vector == 1, 1],
                c='lightcoral', s=50, alpha=0.8, label='Anomaly Patch Feature')

    # 绘制 B 向量的数据点
    plt.scatter(B_2d[0, 0], B_2d[0, 1], marker='*', s=300,
                c='darkgreen', edgecolor='black', linewidth=1, label='Normal Text Feature')
    plt.scatter(B_2d[1, 0], B_2d[1, 1], marker='*', s=300,
                c='darkred', edgecolor='black', linewidth=1, label='Anomaly Text Feature')

    # 添加标题和图例
    plt.title(title)
    plt.legend(loc='upper right')
    plt.xlabel("Dimension 1")
    plt.ylabel("Dimension 2")
    plt.savefig(f"{path}/{_id}_Feature Space Visualization.png",
                dpi=300,
                bbox_inches='tight',
                facecolor='white')
    plt.close()
