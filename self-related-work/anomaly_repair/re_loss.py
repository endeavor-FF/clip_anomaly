#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@File   : re_loss.py
@Author : WangFeng
@Date   : 2024/12/31 10:11
@Desc   : 
"""

import re
import matplotlib.pyplot as plt


def get_loss_ap_list(log_file_path):
    res = []

    with open(log_file_path, 'r') as file:
        for line in file:
            # 查找特定格式的行
            if 'INFO:train:epoch' in line:
                # 使用正则表达式提取数字
                # matches = re.findall(
                #     r'epoch \[(\d+)/(\d+)\] loss:\s*([\d.]+)\s*loss_base:\s*([\d.]+)\s*loss_new:\s*([\d.]+)\s*ap_new:\s*([\d.]+)\s*ap_base:\s*([\d.]+)',
                #     line)
                matches = re.findall(
                    r'epoch \[(\d+)/(\d+)\], group_id: 2 loss:\s*([\d.]+)\s*loss_base:\s*([\d.]+)\s*loss_new:\s*([\d.]+)\s*ap_new:\s*([\d.]+)\s*ap_base:\s*([\d.]+)',
                    line)
                if matches:
                    results = {}
                    results['epoch_current'], results['epoch_total'], results['loss'], results['loss_base'], results[
                        'loss_new'], results['ap_new'], results['ap_base'] = matches[0]
                    res.append(results)
    return res


# 打印提取的数字

if __name__ == "__main__":
    log_file_path = '/Users/fengfeng/Desktop/1231log_train_visa.out'
    data = get_loss_ap_list(log_file_path)
    epochs = [int(item['epoch_current']) for item in data]
    loss_base = [float(item['loss_base']) for item in data]
    loss_new = [float(item['loss_new']) for item in data]
    ap_new = [float(item['ap_new']) for item in data]
    ap_base = [float(item['ap_base']) for item in data]
    fig, axs = plt.subplots(2, 1, figsize=(12, 10))
    fig.suptitle('Training Metrics')

    filtered_epochs = []
    filtered_ap_new = []
    filtered_ap_base = []

    for epoch, ap_n, ap_b in zip(epochs, ap_new, ap_base):
        if ap_n > 0 or ap_b > 0:  # 只保留值不为0的点
            filtered_epochs.append(epoch)
            filtered_ap_new.append(ap_n)
            filtered_ap_base.append(ap_b)

    # 绘制 loss 曲线
    axs[0].plot(epochs, loss_base, marker='o', label='Loss Base', color='blue')
    axs[0].plot(epochs, loss_new, marker='o', label='Loss New', color='orange')
    axs[0].set_title('Loss Curves')
    axs[0].set_xlabel('Epoch')
    axs[0].set_ylabel('Loss')
    axs[0].grid()
    axs[0].legend()

    axs[1].plot(filtered_epochs, filtered_ap_new, marker='o', label='AP New', color='green')
    axs[1].plot(filtered_epochs, filtered_ap_base, marker='o', label='AP Base', color='red')
    axs[1].set_title('AP Curves')
    axs[1].set_xlabel('Epoch')
    axs[1].set_ylabel('AP')
    axs[1].grid()
    axs[1].set_ylim(bottom=0)
    axs[1].legend()

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.show()
