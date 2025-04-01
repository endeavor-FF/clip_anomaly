#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@File   : test1.py
@Author : WangFeng
@Date   : 2025/3/28 13:56
@Desc   : 
"""
import pylab as p
import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import seaborn as sns
import os

import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import seaborn as sns


def visualize_vector_pairs(tuple_list, layer=0, method='tsne', path='./figures', filename='vector_space',
                           title="Feature Space Visualization"):
    """
    Visualize pairs of vectors from a list of tuples in a 2D feature space using PCA or t-SNE.

    Parameters:
        tuple_list (list): List of tuples, each containing (category: str, vector1: np.ndarray [bs, dim],
                           vector2: np.ndarray [bs, dim]).
        layer (int): Layer index to include in the filename. Defaults to 0.
        method (str): Dimensionality reduction method, either 'pca' or 'tsne'. Defaults to 'tsne'.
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

    # Set light gray background
    plt.gca().set_facecolor('#EAECEE')  # Light gray background for axes
    plt.gcf().patch.set_facecolor('#EAECEE')  # Light gray background for figure

    # Add grid for academic style
    plt.grid(True, linestyle='--', color='gray', alpha=0.5)

    # Define color palette for categories (bright and academic)
    categories = sorted(set(t[0] for t in tuple_list))
    colors = ['#E74C3C', '#3498DB', '#2ECC71', '#F1C40F', '#9B59B6', '#E67E22']  # Bright, distinct colors
    if len(categories) > len(colors):
        colors = sns.color_palette("tab10", n_colors=len(categories))  # Fallback to tab10 if needed

    # Plot vectors for each category
    offset = 0
    for i, (category, v1, v2) in enumerate(tuple_list):
        bs = v1.shape[0]
        color = colors[i % len(colors)]

        # Plot vector1 (teacher) - triangle marker
        v1_2d = embedding[offset:offset + bs]
        plt.scatter(v1_2d[:, 0], v1_2d[:, 1], c=[color], s=60, alpha=0.7,
                    marker='^', label=f"{category}_teacher", edgecolors='none')
        offset += bs

        # Plot vector2 (student) - circle marker
        v2_2d = embedding[offset:offset + bs]
        plt.scatter(v2_2d[:, 0], v2_2d[:, 1], c=[color], s=60, alpha=0.7,
                    marker='o', label=f"{category}_student", facecolors='none', edgecolors=color, linewidth=1.5)
        offset += bs

    # Customize plot aesthetics
    plt.title(title, fontsize=14, pad=15, weight='bold', fontfamily='serif')
    plt.xlabel(f"{method.upper()} Dimension 1", fontsize=12, fontfamily='serif')
    plt.ylabel(f"{method.upper()} Dimension 2", fontsize=12, fontfamily='serif')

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
    plt.savefig(f"{path}/{filename}_layer{layer}.png", dpi=300, bbox_inches='tight',
                facecolor='#EAECEE', edgecolor='none')
    plt.close()


def visual_feature_layer(data, is_anomaly=False, layer=0):
    target = 1 if is_anomaly else 0
    ready_plot_list = []
    for _ob, ip, op, l in data:
        # print(f'ip:{ip.shape}')
        ip_cur = ip[l.flatten() == target].squeeze()  # bs 102 16 16
        op_cur = op[l.flatten() == target].squeeze()  # bs 37 37
        print(f'ip_cur:{ip_cur.shape}')
        if ip_cur.shape[0] < 20:
            continue
        ip_cur = np.transpose(ip_cur, (0, 2, 3, 1))
        op_cur = np.transpose(op_cur, (0, 2, 3, 1))

        ip_cur = ip_cur.reshape(ip_cur.shape[0], -1, ip_cur.shape[-1])  # bs -1 dim
        op_cur = op_cur.reshape(op_cur.shape[0], -1, ip_cur.shape[-1])  # bs -1 dim
        ip_mean = np.mean(ip_cur, axis=1, keepdims=False)  # bs dim
        op_mean = np.mean(op_cur, axis=1, keepdims=False)  # bs dim
        ip_mean = ip_mean[:min(30, ip_mean.shape[0]), :]
        op_mean = op_mean[:min(30, op_mean.shape[0]), :]
        ready_plot_list.append((_ob, ip_mean, op_mean))
    visualize_vector_pairs(ready_plot_list)


def from_ckp_visual(cls_path, layer):
    '''
    cls_path:'/root/autodl-tmp/work/RD4AD/327_features/cls'
    '''
    object_list = [f for f in os.listdir(cls_path)
                   if os.path.isdir(os.path.join(cls_path, f)) and not f.startswith('.')]
    total = []
    all_batch = []
    for _object in object_list:
        cur_object_path = os.path.join(cls_path, _object)
        cur_inputs, cur_outputs, cur_labels = load_npy(cur_object_path, layer)
        all_batch.append(cur_inputs.shape[0])
        # bs,3,1,37,37 dim
        # bs 3 1 37 37 dim
        # bs
        total.append([_object, cur_inputs, cur_outputs, cur_labels])
    visual_feature_layer(total, layer=layer)


def load_npy(_path, layer):
    input_total, output_total, labels = None, None, None
    for nmp in os.listdir(_path):
        if os.path.isfile(os.path.join(_path, nmp)):
            if 'input' in nmp and str(layer) in nmp:
                input_total = np.load(os.path.join(_path, nmp))
            elif 'output' in nmp and str(layer) in nmp:
                output_total = np.load(os.path.join(_path, nmp))
            elif 'label' in nmp:
                labels = np.load(os.path.join(_path, nmp))
    return input_total, output_total, labels


if __name__ == '__main__':
    ckp_path = '/root/autodl-tmp/work/RD4AD/327_features/50_cls'
    layer = 3
    from_ckp_visual(ckp_path, layer)

