#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@File   : test.py
@Author : WangFeng
@Date   : 2024/12/31 14:44
@Desc   : 
"""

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
    lst = [0, 1, 3, 5, 2, 8]
    k = 3
    print(f'list中第{k}大的数字为：{quick_select(k, lst)}')
