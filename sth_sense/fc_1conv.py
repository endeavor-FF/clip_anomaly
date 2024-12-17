#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@File   : fc_1conv.py
@Author : WangFeng
@Date   : 2024/12/16 14:32
@Desc   : 
"""

if __name__ == "__main__":
    import torch
    import torch.nn as nn

    # 输入张量 (batch_size, in_channels, sequence_length)
    src_tensor = torch.randn(1, 768, 768)
    # 一维卷积层
    conv = nn.Conv1d(in_channels=768, out_channels=1024, kernel_size=1, stride=1, bias=True)

    # 通过 Conv1d 进行计算
    tensor1 = conv(src_tensor)  # 输出形状: (batch_size, out_channels, sequence_length)

    # 线性层
    ln = nn.Linear(in_features=768, out_features=1024, bias=True)

    # 将 Conv1d 的权重和偏置复制给 Linear
    ln.weight.data = conv.weight.data.view(1024, 768)  # Conv1d 权重形状: (out_channels, in_channels, kernel_size)
    ln.bias.data = conv.bias.data  # Conv1d 和 Linear 偏置形状相同

    # 调整输入形状以适配 Linear (batch_size, sequence_length, in_features)
    tensor2 = ln(src_tensor.transpose(1, 2))  # 输出形状: (batch_size, sequence_length, out_features)

    # 检查输出是否相等 (使用 allclose 而不是 ==)
    print(torch.allclose(tensor2.transpose(1, 2), tensor1, atol=1e-6))
    '''
    输入形状：
Conv1d 的输入形状是 (batch_size, in_channels, sequence_length)。
Linear 的输入形状是 (batch_size, sequence_length, in_features)。
为了让两者作用在相同的数据维度上，需要在输入到 Linear 前调整形状：src_tensor.transpose(1, 2)。
权重和偏置：
Conv1d 的权重是 (out_channels, in_channels, kernel_size)，而 Linear 的权重是 (out_features, in_features)。当 kernel_size=1 时，可以通过 .view(1024, 768) 将卷积层的权重调整为线性层的形状。
偏置部分无需调整，直接复制即可。
输出形状：
Conv1d 的输出形状是 (batch_size, out_channels, sequence_length)。
Linear 的输出形状是 (batch_size, sequence_length, out_features)。
需要对 tensor2 使用 .transpose(1, 2) 来匹配 Conv1d 的输出形状。
    等价性：当 Conv1d 的 kernel_size=1 时，它的行为等价于一个逐点的线性变换，即 线性层 (Linear)。
形状对齐：验证等价性时，需要确保输入和输出的形状对齐。
数值比较：推荐使用 torch.allclose 来比较结果，而不是直接用 ==。
    '''
