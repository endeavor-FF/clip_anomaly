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


if __name__ == "__main__":
    # lst = [0, 1, 3, 5, 2, 8]
    # k = 3
    # print(f'list中第{k}大的数字为：{quick_select(k, lst)}')
    ve = nn.Parameter(torch.randn(1, 2, 768))
    ve1 = torch.zeros((32, ve.shape[-2], ve.shape[-1]),
                      dtype=ve.dtype, device=ve.device)
    new1 = ve + ve1
    new2 = ve.expand(32, 2, 768)
    print(new1 == new2)
