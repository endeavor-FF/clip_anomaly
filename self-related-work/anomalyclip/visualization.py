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


def add_orthogonal_noise_to_visual_vector(visual_vector, binary_mask, noise_scale=1.0):
    """
    给视觉向量中掩膜为1的位置添加正交噪声，使得掩膜为1和0的向量相似度降低

    参数:
    visual_vector: numpy数组，形状为(1, H, W, D)的视觉向量
    binary_mask: numpy数组，形状为(H, W)的0-1二值掩膜
    noise_scale: float，噪声幅度，默认值为1.0

    返回:
    modified_vector: numpy数组，加噪后的视觉向量
    """
    # 检查输入形状
    if visual_vector.shape[1:3] != binary_mask.shape:
        raise ValueError("视觉向量的空间维度与掩膜维度不匹配")
    if visual_vector.shape[0] != 1:
        raise ValueError("视觉向量的第一维必须为1")
    if not np.all(np.isin(binary_mask, [0, 1])):
        raise ValueError("掩膜必须只包含0和1")

    # 获取维度
    _, H, W, D = visual_vector.shape

    # 分离掩膜为0和1的向量
    mask_0 = (binary_mask == 0)
    mask_1 = (binary_mask == 1)

    if np.sum(mask_0) == 0 or np.sum(mask_1) == 0:
        raise ValueError("掩膜中必须同时包含0和1")

    # 提取掩膜为0的向量 (n0, D)
    v0_vectors = visual_vector[0][mask_0].reshape(-1, D)

    # 计算掩膜为0的向量的平均方向
    mean_v0 = np.mean(v0_vectors, axis=0)  # (D,)
    if np.linalg.norm(mean_v0) > 0:
        mean_v0 = mean_v0 / np.linalg.norm(mean_v0)  # 归一化

    # 生成随机噪声基向量
    random_noise = np.random.randn(D)  # (D,)
    random_noise = random_noise / np.linalg.norm(random_noise)  # 归一化

    # 计算正交噪声：移除mean_v0方向的分量
    projection = np.dot(random_noise, mean_v0)
    ortho_noise = random_noise - projection * mean_v0
    if np.linalg.norm(ortho_noise) > 0:
        ortho_noise = ortho_noise / np.linalg.norm(ortho_noise)  # 归一化

    # 扩展正交噪声到与visual_vector相同的形状
    noise = np.zeros((1, H, W, D))
    mask_expanded = binary_mask[np.newaxis, :, :, np.newaxis]
    noise += mask_expanded * (ortho_noise * noise_scale)  # 只在掩膜为1处添加

    # 添加噪声到原始向量
    modified_vector = visual_vector + noise

    return modified_vector


def adjust_v1_based_on_v2_mask_cosine(v1, v2, binary_mask, alpha=0.5, beta=0.5):
    """
    根据v2和掩膜调整v1的值，以余弦相似度衡量远近
    v1[0]靠近v2掩膜为0的向量，远离掩膜为1的向量
    v1[1]靠近v2掩膜为1的向量，远离掩膜为0的向量

    参数:
    v1: numpy数组，形状为(2, 768)
    v2: numpy数组，形状为(37, 37, 768)
    binary_mask: numpy数组，形状为(37, 37)的0-1二值掩膜
    alpha: float，向靠近目标调整的步长因子，默认0.1
    beta: float，向远离目标调整的步长因子，默认0.1

    返回:
    modified_v1: numpy数组，调整后的v1
    """
    # 输入验证
    if v1.shape != (2, 768):
        raise ValueError("v1的形状必须为(2, 768)")
    if v2.shape != (37, 37, 768):
        raise ValueError("v2的形状必须为(37, 37, 768)")
    if binary_mask.shape != (37, 37):
        raise ValueError("掩膜的形状必须为(37, 37)")
    if not np.all(np.isin(binary_mask, [0, 1])):
        raise ValueError("掩膜必须只包含0和1")

    # 计算v2在掩膜为0和1位置的平均向量
    mask_0 = (binary_mask == 0)
    mask_1 = (binary_mask == 1)

    if np.sum(mask_0) == 0 or np.sum(mask_1) == 0:
        raise ValueError("掩膜中必须同时包含0和1")

    v2_mask_0 = v2[mask_0].reshape(-1, 768)  # (n0, 768)
    v2_mask_1 = v2[mask_1].reshape(-1, 768)  # (n1, 768)

    mean_v2_0 = np.mean(v2_mask_0, axis=0)  # (768,)
    mean_v2_1 = np.mean(v2_mask_1, axis=0)  # (768,)

    # 复制v1以进行修改
    modified_v1 = v1.copy()

    # 计算余弦相似度的梯度方向
    def cosine_similarity_gradient(v, target):
        """计算使v向target靠近的余弦相似度梯度"""
        norm_v = np.linalg.norm(v)
        norm_target = np.linalg.norm(target)
        if norm_v == 0 or norm_target == 0:
            return np.zeros_like(v)
        cos_sim = np.dot(v, target) / (norm_v * norm_target)
        grad = (target / norm_target - cos_sim * v / norm_v) / norm_v
        return grad

    # 调整v1[0]：靠近mean_v2_0，远离mean_v2_1
    grad_to_0 = cosine_similarity_gradient(modified_v1[0], mean_v2_0)
    grad_from_1 = -cosine_similarity_gradient(modified_v1[0], mean_v2_1)  # 负号表示远离
    modified_v1[0] += alpha * grad_to_0 + beta * grad_from_1

    # 调整v1[1]：靠近mean_v2_1，远离mean_v2_0
    grad_to_1 = cosine_similarity_gradient(modified_v1[1], mean_v2_1)
    grad_from_0 = -cosine_similarity_gradient(modified_v1[1], mean_v2_0)  # 负号表示远离
    modified_v1[1] += alpha * grad_to_1 + beta * grad_from_0

    return modified_v1


def reshape_v1_second_vector(v1, v2, binary_mask, scale_factor=1.0):
    """
    重塑v1的第二个向量，使其与v2掩膜为1的视觉向量的余弦相似度很大

    参数:
    v1: numpy数组，形状为(2, 768)
    v2: numpy数组，形状为(37, 37, 768)
    binary_mask: numpy数组，形状为(37, 37)的0-1二值掩膜
    scale_factor: float，调整后向量的幅度因子，默认1.0

    返回:
    modified_v1: numpy数组，调整后的v1（仅修改v1[1]）
    """
    # 输入验证
    if v1.shape != (2, 768):
        raise ValueError("v1的形状必须为(2, 768)")
    if v2.shape != (37, 37, 768):
        raise ValueError("v2的形状必须为(37, 37, 768)")
    if binary_mask.shape != (37, 37):
        raise ValueError("掩膜的形状必须为(37, 37)")
    if not np.all(np.isin(binary_mask, [0, 1])):
        raise ValueError("掩膜必须只包含0和1")

    # 计算v2在掩膜为1位置的平均向量
    mask_1 = (binary_mask == 1)

    if np.sum(mask_1) == 0:
        raise ValueError("掩膜中必须包含1")

    v2_mask_1 = v2[mask_1].reshape(-1, 768)  # (n1, 768)
    mean_v2_1 = np.mean(v2_mask_1, axis=0)  # (768,)

    # 复制v1以进行修改
    modified_v1 = v1.copy()

    # 重塑v1[1]使其与mean_v2_1方向一致
    norm_mean_v2_1 = np.linalg.norm(mean_v2_1)
    if norm_mean_v2_1 == 0:
        raise ValueError("掩膜为1的平均向量范数为0，无法调整")

    # 将v1[1]设置为mean_v2_1的单位向量方向，并按scale_factor缩放
    modified_v1[1] = (mean_v2_1 / norm_mean_v2_1) * scale_factor
    modified_v1[1] = mean_v2_1

    return modified_v1


def full_visualization_pipeline(A, B, mask_vector, path, _id, path_name,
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
    # A_original = A.numpy().copy()
    # C = A_original[mask_vector.numpy() == 1]
    # A = add_orthogonal_noise_to_visual_vector(A.unsqueeze(0).numpy(), mask_vector.numpy(), 3).squeeze()

    # B = reshape_v1_second_vector(B.numpy(), A, mask_vector.numpy())
    C = None
    path_name = str(path_name)
    path_name_lst = path_name.split('/')
    pathh = '-'.join(path_name_lst[-5:])
    path += pathh
    path_str = path
    if not os.path.exists(path_str):
        os.mkdir(path_str)
    visualize_feature_space_new(A.reshape(-1, 768), B, C, mask_vector.flatten(), path_str, _id)

    # A_exp = A.reshape(37, 37, 1, 768)
    # B_exp = B.reshape(1, 1, 2, 768)

    # 计算哈达玛积并聚合
    # hadamard = A_exp * B_exp
    # hadamard_sum = hadamard.sum(axis=-1)  # (37,37,2)
    #
    # # Softmax归一化
    # hadamard_softmax = np.exp(hadamard_sum) / np.exp(hadamard_sum).sum(axis=2, keepdims=True)
    #
    # # ==================== 相似度计算 ====================
    # def _cosine_sim(a, b):
    #     return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8)

    # def _euclidean_sim(a, b):
    #     return 1 / (1 + np.linalg.norm(a - b))
    #
    # sim_func = _cosine_sim if sim_type == 'cosine' else _euclidean_sim
    # similarity_cube = np.zeros((37, 37, 2))
    #
    # for i in range(37):
    #     for j in range(37):
    #         similarity_cube[i, j, 0] = sim_func(A[i, j], B[0])
    #         similarity_cube[i, j, 1] = sim_func(A[i, j], B[1])

    # def save_single_plot(fig_id, plot_func, **kwargs):
    #     """通用保存函数"""
    #     fig = plt.figure(figsize=kwargs.get('figsize', (12, 8)))
    #     plot_func(fig)
    #     plt.savefig(f"{path_str}/{_id}_{fig_id}.png",
    #                 dpi=kwargs.get('dpi', 300),
    #                 bbox_inches='tight',
    #                 facecolor='white')
    #     plt.close(fig)

    # def plot_hadamard(fig):
    #     ax1 = fig.add_subplot(121)
    #     im0 = ax1.imshow(hadamard_softmax[:, :, 0], cmap='Blues',
    #                      interpolation='spline16', origin='lower')
    #     plt.colorbar(im0, ax=ax1).set_label('Normal Activation')
    #
    #     ax2 = fig.add_subplot(122)
    #     im1 = ax2.imshow(hadamard_softmax[:, :, 1], cmap='Reds',
    #                      interpolation='spline16', origin='lower')
    #     plt.colorbar(im1, ax=ax2).set_label('Anomaly Activation')
    #     fig.suptitle("Hadamard Product Activation Maps")
    #
    # save_single_plot("hadamard", plot_hadamard, figsize=(20, 8))

    # ---------- 组件3：相似度分析视图 ----------
    # def plot_similarity(fig):
    #     # gs = fig.add_gridspec(1, 2, width_ratios=[1, 1])  # 调整网格布局为1行2列
    #
    #     # 热力图
    #     ax1 = fig.add_subplot(121)
    #     im = ax1.imshow(similarity_cube[:, :, 1], cmap='coolwarm',
    #                     vmin=0, vmax=1, origin='lower')
    #     plt.colorbar(im, ax=ax1).set_label(f'Anomaly Text {sim_type} Similarity')
    #
    #     # 掩码叠加
    #     ax3 = fig.add_subplot(122)
    #     ax3.imshow(mask_vector, cmap='coolwarm',  # 使用与热力图相同的颜色映射
    #                vmin=0, vmax=1,  # 限制值范围与热力图一致
    #                origin='lower')
    #     ax3.set_title("Anomaly True Mask")
    #
    # save_single_plot("similarity", plot_similarity, figsize=(20, 8))

    return 0


import numpy as np
import matplotlib.pyplot as plt
import umap
from sklearn.metrics.pairwise import cosine_similarity


def visualize_feature_space(A, B, C, color_vector, path, _id, title="Multimodal Vector Space"):
    """
    可视化 A 向量和 B 向量在特征空间中的分布。

    参数:
        A (np.ndarray): 形状为 (1369, 768) 的图像块特征矩阵。
        B (np.ndarray): 形状为 (2, 768) 的文本嵌入向量矩阵。
        color_vector (np.ndarray): 形状为 (1369,) 的异常标注矩阵（0 正常，1 异常）。
        title (str): 图的标题，默认为 "Feature Space Visualization"。
    """
    # 合并 A 和 B 用于降维
    combined = np.vstack((A, B, C))

    # 使用 UMAP 降维到 2D
    reducer = umap.UMAP(random_state=42)
    embedding = reducer.fit_transform(combined)

    # 分离降维后的 A 和 B
    A_2d = embedding[:A.shape[0], :]
    B_2d = embedding[A.shape[0]:, :]
    C_2d = embedding[A.shape[0] + B.shape[0]:, :]

    # 设置画布大小
    plt.figure(figsize=(12, 8))

    # 绘制 A 向量的数据点
    plt.scatter(A_2d[color_vector == 0, 0], A_2d[color_vector == 0, 1],
                c='lightgreen', s=50, alpha=0.8, label='Repair Normal Patch Feature')
    plt.scatter(A_2d[color_vector == 1, 0], A_2d[color_vector == 1, 1],
                c='lightcoral', s=50, alpha=0.8, label='Original Anomaly Patch Feature')

    plt.scatter(C_2d[:, 0], C_2d[:, 1],
                c='blue', s=50, alpha=0.8, label='Repair Anomaly Patch')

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


def visualize_feature_space_new(A, B, C, color_vector, path, _id, title="Multimodal Feature Space Visualization"):
    """
    Visualize the distribution of image patch features (A), text embeddings (B), and repaired anomaly features (C)
    in a 2D feature space using UMAP dimensionality reduction, with a gray background and distinct colors.

    Parameters:
        A (np.ndarray): Image patch feature matrix of shape (1369, 768).
        B (np.ndarray): Text embedding matrix of shape (2, 768).
        C (np.ndarray): Repaired anomaly patch feature matrix of shape (n, 768).
        color_vector (np.ndarray): Anomaly label vector of shape (1369,) with values 0 (normal) or 1 (anomaly).
        path (str): Directory path to save the figure.
        _id (str): Unique identifier for the saved figure file.
        title (str, optional): Figure title. Defaults to "Multimodal Feature Space Visualization".

    Returns:
        None: Saves the visualization as a high-resolution PNG file.
    """
    # Combine A, B, and C for dimensionality reduction
    # combined = np.vstack((A, B, C))
    combined = np.vstack((A, B))

    # Perform UMAP dimensionality reduction to 2D
    reducer = umap.UMAP(n_components=2, random_state=42, n_neighbors=15, min_dist=0.1)
    embedding = reducer.fit_transform(combined)

    # Separate the reduced embeddings
    A_2d = embedding[:A.shape[0], :]  # Image patch features
    B_2d = embedding[A.shape[0]:A.shape[0] + B.shape[0], :]  # Text embeddings
    # C_2d = embedding[A.shape[0] + B.shape[0]:, :]  # Repaired anomaly features

    # Initialize figure with academic styling
    plt.figure(figsize=(10, 8), dpi=300)

    # Set gray background
    plt.gca().set_facecolor('#EAECEE')  # Light gray background for axes
    plt.gcf().patch.set_facecolor('#EAECEE')  # Light gray background for figure

    # Manually add grid for academic style
    plt.grid(True, linestyle='--', color='gray', alpha=0.5)

    # Plot image patch features with more distinct colors
    plt.scatter(A_2d[color_vector == 0, 0], A_2d[color_vector == 0, 1],
                c='#2ECC71', s=30, alpha=0.7, label='Normal Patch Features', edgecolors='none')
    plt.scatter(A_2d[color_vector == 1, 0], A_2d[color_vector == 1, 1],
                c='#E74C3C', s=30, alpha=0.7, label='Anomaly Patch Features', edgecolors='none')

    # # Plot repaired anomaly patch features
    # plt.scatter(C_2d[:, 0], C_2d[:, 1],
    #             c='#3498DB', s=30, alpha=0.7, label='Repaired Anomaly Features', edgecolors='none')

    # Plot text embeddings with distinct markers and bolder colors
    plt.scatter(B_2d[0, 0], B_2d[0, 1], marker='*', s=250, c='#27AE60',
                edgecolors='k', linewidth=0.8, label='Normal Text Embedding')
    plt.scatter(B_2d[1, 0], B_2d[1, 1], marker='*', s=250, c='#C0392B',
                edgecolors='k', linewidth=0.8, label='Anomaly Text Embedding')

    # Customize plot aesthetics
    plt.title(title, fontsize=14, pad=15, fontfamily="serif")
    plt.xlabel("UMAP Dimension 1", fontsize=12, fontfamily="serif")
    plt.ylabel("UMAP Dimension 2", fontsize=12, fontfamily="serif")
    plt.legend(loc='upper right', fontsize=10, frameon=True, edgecolor='black',
               bbox_to_anchor=(1.15, 1.0), borderaxespad=0.)

    # Adjust layout and remove top/right spines
    plt.gca().spines['top'].set_visible(False)
    plt.gca().spines['right'].set_visible(False)
    plt.gca().spines['left'].set_color('gray')
    plt.gca().spines['bottom'].set_color('gray')
    plt.tick_params(axis='both', which='major', labelsize=10)

    # Save figure with high resolution
    plt.savefig(f"{path}/{_id}_Feature_Space_Visualization.png",
                dpi=300, bbox_inches='tight', facecolor='#EAECEE', edgecolor='none')
    plt.close()
