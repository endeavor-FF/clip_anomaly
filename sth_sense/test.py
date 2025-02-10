#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@File   : test.py
@Author : WangFeng
@Date   : 2024/12/31 14:44
@Desc   : 
"""
import torch
import torch.nn as nn

'''
reward_model
refence_model
target_model
q,chosen_response,reject_response
loss = max(q,c,r) + kl(refence_model,target_model)

orpo  chonse/reject

'''

import random


def quick_select(k, lst):
    if len(lst) <= 1:
        return lst[0]
    p = random.choice(lst)
    right, middle, left = [], [], []
    for num in lst:
        if num > p:
            right.append(num)
        elif num == p:
            middle.append(num)
        else:
            left.append(num)

    if k - 1 <= len(right):
        return right[k - 1]
    elif k <= len(right) + len(middle):
        return middle[0]
    else:
        return quick_select(k - len(right) - len(middle), left)


def forward(x: torch.Tensor):
    print(type(x))
    return x


if __name__ == "__main__":
    # lst = [0, 1, 3, 5, 2, 8]
    # k = 3
    # print(f'list中第{k}大的数字为：{quick_select(k, lst)}')
    # ve = nn.Parameter(torch.randn(1, 2, 768))
    # ve1 = torch.zeros((32, ve.shape[-2], ve.shape[-1]),
    #                   dtype=ve.dtype, device=ve.device)
    # new1 = ve + ve1
    # new2 = ve.expand(32, 2, 768)
    # print(new1 == new2)

    # vision = torch.randn(1, 768)
    # text = torch.randn(1, 768, 2)
    # fin = vision @ text
    # vision1 = vision.unsqueeze(1)
    # # print(vision1.shape)
    # fin2 = vision.unsqueeze(1) @ text
    # # (B, 1, 1, 768) * (1, 1, 2, 768)
    # vision = torch.randn(32, 1370, 1, 768)
    # text = torch.randn(1, 1, 2, 768)
    # text1 = text.expand(32, 1370, 2, 768)
    # vision1 = vision.expand(32, 1370, 2, 768)
    # fin = vision * text  # 32 , 1370, 2, 768
    # fin2 = vision1 * text1
    # print(fin.sum(-1).shape)
    # print(fin == fin2)

    # vector = torch.randn(32, 518, 518, 2)
    # print(vector[..., 1] == vector[:, :, :, 1])
    # print(vector[:, :, :, 1].shape)

    sim = torch.randn(32, 518, 518, 2)
    # sim = sim.softmax(-1)
    # map = (sim[..., 1] + 1 - sim[..., 0]) / 2.0
    # map2 = sim[..., 1]
    #
    # # 判断两个张量是否大致相等
    # are_close = torch.allclose(map, map2, rtol=1e-03, atol=1e-08)
    # print(are_close)

    sim1 = torch.randn(32, 518, 518, 2)

    #
    # forward(sim)
    # a = []
    # b = [[0 for _ in range(3)] for _ in range(5)]
    # for i in range(9):
    #     a.append(b)
    # import numpy as np
    # a = np.array(a)
    # print(a.shape
    text_features = torch.randn(6, 1370, 1, 768)
    print(text_features[0].shape)
