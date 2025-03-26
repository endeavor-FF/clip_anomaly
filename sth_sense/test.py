#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@File   : test_.py
@Author : WangFeng
@Date   : 2024/12/31 14:44
@Desc   : 
"""
import torch
import torch.nn as nn
import numpy as np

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


class RepairLearner(nn.Module):
    def __init__(self, in_channels=768):
        super(RepairLearner, self).__init__()
        self.attention = nn.MultiheadAttention(embed_dim=in_channels, num_heads=8)
        self.conv1 = nn.Conv2d(in_channels, in_channels, kernel_size=1)

    def forward(self, x_v, x_t):
        # x shape: (batch_size, 768, height, width)
        b, c, h, w = x_v.size()
        _, n, _ = x_t.shape
        x_v_flattened = x_v.view(b, c, -1).permute(2, 0, 1)  # Reshape to (height * width, batch_size, channels)
        x_t_flattened = x_t.permute(1, 0, 2)
        attn_output, _ = self.attention(x_t_flattened, x_v_flattened, x_v_flattened)
        x_attention = attn_output.permute(1, 2, 0).view(b, c, h, w)
        # Further refinement through convolution
        x = self.conv1(x_attention)
        return x


class CrossAttention(nn.Module):

    def __init__(self, dim_v, dim_t, dim_out, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim_out // num_heads
        self.dim_out = dim_out

        self.scale = qk_scale or dim_out ** -0.5
        self.beta_t = 1
        self.q_proj_pre = nn.Conv1d(dim_t, dim_out, kernel_size=1)
        self.k_proj_pre_1 = nn.Conv1d(dim_v, dim_out, kernel_size=1)
        self.v_proj_pre_1 = nn.Conv1d(dim_v, dim_out, kernel_size=1)
        self.proj_post_t = nn.Conv1d(dim_out, dim_out, kernel_size=1)

        self._initialize_weights()

    def _initialize_weights(self):
        """Initialize the weights."""
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                module.weight.data.normal_(mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                module.bias.data.zero_()
            elif isinstance(module, nn.LayerNorm):
                module.bias.data.zero_()
                module.weight.data.fill_(1.0)

    def forward(self, F_t, F_s):
        B1, N1, C1 = F_t.shape
        B2, N2, C2 = F_s.shape
        assert B1 == B2
        q_t = self.q_proj_pre(F_t.permute(0, 2, 1)).permute(0, 2, 1).reshape(B1, N1, self.num_heads, self.head_dim)  # 1
        k_s = self.k_proj_pre_1(F_s.permute(0, 2, 1)).permute(0, 2, 1).reshape(B2, N2, self.num_heads,
                                                                               self.head_dim)  # 1
        v_s = self.v_proj_pre_1(F_s.permute(0, 2, 1)).permute(0, 2, 1).reshape(B2, N2, self.num_heads,
                                                                               self.head_dim)  # 1
        attn_t = torch.einsum('bnkc,bmkc->bknm', q_t, k_s) * self.beta_t
        attn_t = attn_t.softmax(dim=-1)
        F_t_a = torch.einsum('bknm,bmkc->bnkc', attn_t, v_s).reshape(B1, N1, self.dim_out)
        F_t_a = self.proj_post_t(F_t_a.permute(0, 2, 1)).permute(0, 2, 1)
        F_t_a = F_t_a / F_t_a.norm(dim=-1, keepdim=True)

        return F_t_a


class RepairLearner(nn.Module):
    def __init__(self, in_channels=768):
        super(RepairLearner, self).__init__()
        self.attention1 = CrossAttention(in_channels, in_channels, in_channels)
        self.attention2 = CrossAttention(in_channels, in_channels, in_channels)

    def forward(self, x_v, x_t):
        # x shape: (batch_size, 768, N)
        x_v_attn = self.attention1(x_v, x_t)
        x = self.attention2(x_v, x_v_attn)
        return x


class UnifiedPRepair(nn.Module):
    def __init__(self, dim=768, num_heads=8):
        super().__init__()

        # 统一的多头注意力层
        self.unified_attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)

        # 修复层
        self.repair_mlp = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.GELU(),
            nn.Linear(dim, dim)
        )
        self.norm = nn.LayerNorm(dim)

    def forward(self, img_feats, text_feats):
        """
        输入:
            img_feats: (b,37,37,768)
            text_feats: (b,2,768) → [异常描述, 正常描述]
        输出:
            repaired_feats: (b,37,37,768)
        """
        b, h, w, c = img_feats.shape
        img_flat = img_feats.view(b, h * w, c)  # (b,1369,768)

        # 分离并投影异常/正常文本特征
        abnormal_text = text_feats[:, 1:2, :]  # (b,1,768)

        # 统一注意力计算（图像作为Query，合并文本作为Key/Value）
        attn_output, attn_weights = self.unified_attn(
            query=img_flat,
            key=text_feats,
            value=text_feats
        )  # attn_output: (b,1369,768), attn_weights: (b,1369,2)

        # 从注意力权重中分离异常/正常响应
        normal_attn = attn_weights[:, :, 0]  # (b,1369) → 对异常文本的注意力
        abnormal_attn = attn_weights[:, :, 1]  # (b,1369) → 对正常文本的注意力

        # 计算修复权重（对比异常与正常注意力）
        repair_weight = torch.sigmoid(abnormal_attn - normal_attn).unsqueeze(-1)  # (b,1369,1)

        # 特征修复（仅使用异常文本引导）
        abnormal_text_expanded = abnormal_text.expand(-1, h * w, -1)  # (b,1369,768)
        fused_feats = torch.cat([img_flat, abnormal_text_expanded], dim=-1)
        repaired_feats_flat = self.repair_mlp(fused_feats)

        # 加权融合
        final_feats_flat = img_flat + repair_weight * repaired_feats_flat
        return self.norm(final_feats_flat).view(b, h, w, c)

    def _init_weights(self):
        # 初始化注意力层的查询、键、值投影矩阵
        nn.init.xavier_uniform_(self.unified_attn.in_proj_weight, gain=0.5)  # 缩小初始注意力范围
        nn.init.zeros_(self.unified_attn.in_proj_bias)
        nn.init.xavier_uniform_(self.unified_attn.out_proj.weight)
        nn.init.zeros_(self.unified_attn.out_proj.bias)

        # 初始化修复MLP
        for layer in self.repair_mlp:
            if isinstance(layer, nn.Linear):
                nn.init.orthogonal_(layer.weight)  # 正交初始化保持特征独立性
                nn.init.constant_(layer.bias, 0)

        # 可选：如果添加了LayerNorm，初始化缩放参数为1，偏移为0
        if hasattr(self, 'norm'):
            nn.init.ones_(self.norm.weight)
            nn.init.zeros_(self.norm.bias)


class FocalLoss(nn.Module):
    """
    copy from: https://github.com/Hsuxu/Loss_ToolBox-PyTorch/blob/master/FocalLoss/FocalLoss.py
    This is a implementation of Focal Loss with smooth label cross entropy supported which is proposed in
    'Focal Loss for Dense Object Detection. (https://arxiv.org/abs/1708.02002)'
        Focal_Loss= -1*alpha*(1-pt)*log(pt)
    :param alpha: (tensor) 3D or 4D the scalar factor for this criterion
    :param gamma: (float,double) gamma > 0 reduces the relative loss for well-classified examples (p>0.5) putting more
                    focus on hard misclassified example
    :param smooth: (float,double) smooth value when cross entropy
    :param balance_index: (int) balance class index, should be specific when alpha is float
    :param size_average: (bool, optional) By default, the losses are averaged over each loss element in the batch.
    """

    def __init__(self, apply_nonlin=None, alpha=None, gamma=2, balance_index=1, smooth=1e-5, size_average=True):
        super(FocalLoss, self).__init__()
        self.apply_nonlin = apply_nonlin
        self.alpha = alpha
        self.gamma = gamma
        self.balance_index = balance_index
        self.smooth = smooth
        self.size_average = size_average

        if self.smooth is not None:
            if self.smooth < 0 or self.smooth > 1.0:
                raise ValueError('smooth value should be in [0,1]')

    def forward(self, logit, target):
        if self.apply_nonlin is not None:
            logit = self.apply_nonlin(logit)
        num_class = logit.shape[1]

        if logit.dim() > 2:
            # N,C,d1,d2 -> N,C,m (m=d1*d2*...)
            logit = logit.view(logit.size(0), logit.size(1), -1)
            logit = logit.permute(0, 2, 1).contiguous()
            logit = logit.view(-1, logit.size(-1))
        target = torch.squeeze(target, 1)
        target = target.view(-1, 1)
        alpha = self.alpha

        if alpha is None:
            alpha = torch.ones(num_class, 1)
        elif isinstance(alpha, (list, np.ndarray)):
            assert len(alpha) == num_class
            alpha = torch.FloatTensor(alpha).view(num_class, 1)
            alpha = alpha / alpha.sum()
        elif isinstance(alpha, float):
            alpha = torch.ones(num_class, 1)
            alpha = alpha * (1 - self.alpha)
            alpha[self.balance_index] = self.alpha

        else:
            raise TypeError('Not support alpha type')

        if alpha.device != logit.device:
            alpha = alpha.to(logit.device)

        idx = target.cpu().long()

        one_hot_key = torch.FloatTensor(target.size(0), num_class).zero_()
        one_hot_key = one_hot_key.scatter_(1, idx, 1)
        if one_hot_key.device != logit.device:
            one_hot_key = one_hot_key.to(logit.device)

        if self.smooth:
            one_hot_key = torch.clamp(
                one_hot_key, self.smooth / (num_class - 1), 1.0 - self.smooth)
        pt = (one_hot_key * logit).sum(1) + self.smooth
        logpt = pt.log()

        gamma = self.gamma

        alpha = alpha[idx]
        alpha = torch.squeeze(alpha)
        loss = -1 * alpha * torch.pow((1 - pt), gamma) * logpt

        if self.size_average:
            loss = loss.mean()
        return loss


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
    text_features = torch.randn(6, 1370)
    text_features2 = torch.randn(6, 1370)
    print((0.4 * text_features2 + 0.6 * text_features).shape)
    # text_features = text_features / text_features.norm(-1, keepdim=True)
    # text_features = torch.norm(text_features, dim=-1)
    # text_features2 = torch.norm(text_features2, dim=-1)
    # text_features2 = text_features2 / text_features2.norm(-1, keepdim=True)
    # a = (text_features - text_features2)
    # # a = torch.sum(a, dim=-1)
    # c = torch.sum(text_features, dim=-1)
    # channel_weights = nn.Parameter(torch.ones(768))
    #
    # # 计算异常分数 [B,N]
    # anomaly_scores = torch.sum(a * channel_weights.view(1, 1, -1), dim=2) / 768 ** 0.5  # 缩放保持数值稳定
    # # pred_mask = torch.sigmoid(anomaly_scores)  # [B,N]
    # print(1)
    # pr_px_1 = torch.randn(6, 518, 518)
    # pr_px_2 = torch.randn(6, 518, 518)
    # can_k = -2000
    # pr_sp_1 = np.partition(pr_px_1.reshape(pr_px_1.shape[0], -1), kth=can_k)[:, can_k:]
    # pr_sp_2 = np.partition(pr_px_2.reshape(pr_px_2.shape[0], -1), kth=can_k)[:, can_k:]
    # pr_sp_tmp = np.mean(pr_sp_1, axis=1) + np.mean(pr_sp_2, axis=1)
    # pr_sp_tmp = (pr_sp_tmp - pr_sp_tmp.min()) / (pr_sp_tmp.max() - pr_sp_tmp.min())
    # pr_sp = pr_sp_tmp
    import torch.nn.functional as F

    # n = torch.randn(6, 1370, 768)
    #
    # cos_loss = torch.nn.CosineSimilarity()
    # for _ in range(60):
    #     fs = torch.randn(1, 1000)
    #     ft = torch.randn(1, 1000)
    #     print(torch.mean(cos_loss(fs, ft)))
    # ft_norm = F.normalize(ft, p=2)
    # a = 1 - F.cosine_similarity(fs, ft)
    # a_map = torch.unsqueeze(a, dim=1)
    # print(1)

    # # 假设 n 是一个形状为 (6, 1370, 768) 的张量
    # n = torch.randn(6, 1, 768)
    # b = torch.randn(6, 1, 768)
    #
    # # 选择一个要对比的向量（例如 n 的第一个向量）
    # vec_1 = n[0]  # (1370, 768) 选择一个样本
    #
    # # 将 vec_1 归一化为单位向量
    # vec_1_norm = vec_1 / vec_1.norm(dim=-1, keepdim=True)  # 单位化处理
    #
    # # 初始化一个与 vec_1 余弦相似度最大（方向一致）的向量 2
    # # 这里我们可以简单地使用与 vec_1 相同的方向
    # vec_2 = vec_1_norm  # 向量2与向量1方向一致
    #
    # # 如果需要随机初始化向量 2 并使其与 vec_1 的方向一致，可以如下操作：
    # vec_2_random = torch.randn_like(vec_1)  # 随机初始化
    # vec_2_random_norm = vec_2_random / vec_2_random.norm(dim=-1, keepdim=True)  # 归一化
    #
    # # 使 vec_2_random 与 vec_1 的方向一致
    # vec_2_final = vec_2_random_norm * vec_1_norm.norm(dim=-1, keepdim=True)  # 保持长度一致
    #
    # print(vec_2_final.shape)
    # print(vec_1.shape)
    # cos_sim = F.cosine_similarity(vec_2_final, vec_1)
    #
    # print(cos_sim)
    def setup_seed(seed):
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        np.random.seed(seed)
        random.seed(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


    setup_seed(444)
    for i in range(10):
        print(torch.rand(1).item())
