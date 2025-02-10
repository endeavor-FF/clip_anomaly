#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@File   : loss_analysis.py
@Author : WangFeng
@Date   : 2025/2/10 13:26
@Desc   : 
"""
import re

if __name__ == "__main__":
    log_path = '/Users/fengfeng/Desktop/output_shell.log'
    epoch_losses = []

    # 正则表达式匹配epoch和对应的loss
    pattern = re.compile(r"epoch_(\d+)#### loss:([\d\.]+) img_loss:([\d\.]+)")

    # 打开日志文件并逐行读取
    with open(log_path, 'r') as file:
        for line in file:
            match = pattern.search(line)
            if match:
                epoch = int(match.group(1))  # 提取 epoch
                loss = float(match.group(2))  # 提取 loss
                img_loss = float(match.group(3))  # 提取 img_loss
                epoch_losses.append([epoch, loss, img_loss])

    # 打印结果
    for entry in epoch_losses:
        print(entry)
