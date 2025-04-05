#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@File   : clip_distillation.py
@Author : WangFeng
@Date   : 2025/2/13 14:19
@Desc   :
"""
import torch.nn as nn
from startup import open_clip
from collections import OrderedDict
import torch
import torch.nn.functional as F
from typing import Optional, Callable


class LayerScale(nn.Module):
    def __init__(self, dim, init_values=1e-5, inplace=False):
        super().__init__()
        self.inplace = inplace
        self.gamma = nn.Parameter(init_values * torch.ones(dim))

    def forward(self, x):
        return x.mul_(self.gamma) if self.inplace else x * self.gamma


class CrossModalAdapter(nn.Module):
    def __init__(self, dim=512):
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, num_heads=8)

    def forward(self, text_feat, visual_feat):
        # text_feat: [batch, seq_len, dim]
        # visual_feat: [batch, h*w, dim]
        attn_out, _ = self.attn(
            query=text_feat.permute(1, 0, 2),
            key=visual_feat.permute(1, 0, 2),
            value=visual_feat.permute(1, 0, 2)
        )
        return attn_out.permute(1, 0, 2) + text_feat  # 残差连接


class LayerNorm(nn.LayerNorm):
    """Subclass torch's LayerNorm (with cast back to input dtype)."""

    def forward(self, x: torch.Tensor):
        orig_type = x.dtype
        x_norm = F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        return x_norm.to(orig_type)


class Attention(nn.Module):
    def __init__(self, out_dim, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0.,
                 settings=''):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(out_dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.settings = settings

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        # original self-attention for the original path
        attn_ori = (q @ k.transpose(-2, -1)) * self.scale
        M = attn_ori.max().item()
        attn_ori = (attn_ori - M).softmax(dim=-1)
        attn_ori = self.attn_drop(attn_ori)

        # replace k & q by v
        k = v
        q = k

        # resnets have only one self-attention, norm and larger scale perform better
        if self.settings == 'resnet':
            k = k / (k.norm(p=2, dim=-1, keepdim=True) + 1e-6)
            q = k
            scale = self.scale * 8
        else:
            scale = self.scale

        # self-attention, higher temperate for resnets performs better
        attn = (q @ k.transpose(-2, -1)) * scale
        attn = (attn).softmax(dim=-1)
        attn = self.attn_drop(attn)
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)  # clip_surgery
        # x = v.transpose(1, 2).reshape(B, N, C) # mask_clip
        x_ori = (attn_ori @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj_drop(self.proj(x))
        x_ori = self.proj_drop(self.proj(x_ori))
        return [x, x_ori]


class ResidualAttentionBlock(nn.Module):
    def __init__(
            self,
            d_model: int,
            n_head: int,
            attn_mask: torch.Tensor = None,
            mlp_ratio: float = 4.0,
            ls_init_value: float = None,
            act_layer: Callable = nn.GELU,
            norm_layer: Callable = nn.LayerNorm,
            is_cross_attention: bool = False,
            idx: int = 12,
    ):
        super().__init__()
        self.idx = idx
        self.ln_1 = norm_layer(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_head)
        self.attn = Attention(d_model, d_model, n_head, True)
        self.ls_1 = LayerScale(d_model, ls_init_value) if ls_init_value is not None else nn.Identity()
        if is_cross_attention:
            self.ln_1_kv = norm_layer(d_model)

        self.ln_2 = norm_layer(d_model)
        mlp_width = int(d_model * mlp_ratio)
        self.mlp = nn.Sequential(OrderedDict([
            ("c_fc", nn.Linear(d_model, mlp_width)),
            ("gelu", act_layer()),
            ("c_proj", nn.Linear(mlp_width, d_model))
        ]))
        self.ls_2 = LayerScale(d_model, ls_init_value) if ls_init_value is not None else nn.Identity()
        self.attn_mask = attn_mask

    def attention(
            self,
            q_x: torch.Tensor,
            k_x: Optional[torch.Tensor] = None,
            v_x: Optional[torch.Tensor] = None,
    ):
        k_x = k_x if k_x is not None else q_x
        v_x = v_x if v_x is not None else q_x
        self.attn_mask = self.attn_mask.to(dtype=q_x.dtype, device=q_x.device) if self.attn_mask is not None else None
        if isinstance(self.attn, Attention):
            x = q_x.transpose(0, 1)
            x, x_ori = self.attn(x)

            return [x.transpose(0, 1), x_ori.transpose(0, 1)]
        else:
            return self.attn(q_x, k_x, v_x, need_weights=False, attn_mask=self.attn_mask)[0]

    def forward(
            self,
            q_x: torch.Tensor,
            k_x: Optional[torch.Tensor] = None,
            v_x: Optional[torch.Tensor] = None,
    ):
        k_x = self.ln_1_kv(k_x) if hasattr(self, "ln_1_kv") and k_x is not None else None
        v_x = self.ln_1_kv(v_x) if hasattr(self, "ln_1_kv") and v_x is not None else None

        x = q_x
        # dual paths for blocks deeper than "d"
        if isinstance(self.attn, Attention):
            if isinstance(x, list):
                x_new, x_ori = x
                x_res = self.attention(self.ln_1(x_ori))
                x_res_new, x_ori_res = x_res
                x_ori = x_ori + x_ori_res
                x_ori = x_ori + self.mlp(self.ln_2(x_ori))
                x_fin = x_new + x_res_new  # skip ffn for the new path
                return [x_fin, x_ori]

            # start of dual path
            else:
                x_res = self.attention(self.ln_1(x))
                if isinstance(x_res, list):
                    x_res_new, x_ori_res = x_res
                    x_ori = x + x_ori_res
                    x_ori = x_ori + self.mlp(self.ln_2(x_ori))
                    x = x + x_res_new
                    return [x, x_ori]


        # singl path before "d"
        else:
            x = x + self.attention(self.ln_1(x))
            x = x + self.mlp(self.ln_2(x))
        '''tmp, attn = self.attention(q_x=self.ln_1(q_x), k_x=k_x, v_x=v_x, attn_mask=attn_mask)
        x = q_x + self.ls_1(tmp)
        x = x + self.ls_2(self.mlp(self.ln_2(x)))'''
        return x


class Decoder(nn.Module):
    def __init__(self, layers, dim=1024):
        super().__init__()
        self.resblocks = nn.ModuleList([
            ResidualAttentionBlock(
                dim, 8, None, 4.0, ls_init_value=None, act_layer=nn.GELU,
                norm_layer=LayerNorm,
                idx=idx)
            for idx in range(layers)
        ])

    def forward(self, x, lst):
        idx = 0
        out_tokens = []
        for r in self.resblocks:
            idx += 1
            x = r(x)
            if idx in lst:
                out_tokens.append(x[0])
                out_tokens.append(x[1])
        return x, out_tokens


class LinearWithDropout(nn.Module):
    def __init__(self, in_features, out_features, dropout_prob=0.5):
        super(LinearWithDropout, self).__init__()
        # 定义线性层
        self.linear = nn.Sequential(
            nn.Linear(in_features, 512),  # 输入到瓶颈层
            nn.ReLU(),  # ReLU 激活函数
            nn.Linear(512, out_features)  # 瓶颈层到输出层
        )
        # 定义Dropout层
        self.dropout = nn.Dropout(dropout_prob)

    def forward(self, x):
        # 先进行线性变换，再进行Dropout操作
        x = self.linear(x)
        x = self.dropout(x)
        return x


class CLIPDistillBaseline(nn.Module):
    def __init__(self, args):
        super().__init__()
        # img_size = args.image_size
        img_size = 518
        scales = (2, 999)
        self.args = args
        # device = args.device
        device = 'cpu'
        self.clip_model, self.preprocess_train, self.preprocess_val = open_clip.create_model_and_transforms(
            'ViT-L-14-336', img_size=img_size, pretrained='openai', scales=scales
        )
        self.clip_model.eval()
        self.tokenizer = open_clip.get_tokenizer('ViT-L-14-336')
        self.device = device
        self.dtype = self.clip_model.dtype
        self.decoder = Decoder(6)
        self.linear_fusion = LinearWithDropout(3 * 768, 768)

    def forward(self, x):
        with torch.no_grad():
            image_features, post_patch_tokens, ori_patch_tokens = self.clip_model.encode_image(x, [6, 12, 18, 24])
        '''
            ori_patch_tokens[0] : layer_6_ori  ✅
            ori_patch_tokens[1] : layer_12_new  ✅
            ori_patch_tokens[2] : layer_12_ori
            ori_patch_tokens[3] : layer_18_new ✅
            ori_patch_tokens[4] : layer_18_ori
            ori_patch_tokens[5] : layer_24_new ✅
            ori_patch_tokens[6] : layer_24_ori
        '''
        selected_layer = [1, 3, 5]

        select_feats = [post_patch_tokens[idx] for idx in range(len(post_patch_tokens)) if idx in selected_layer]

        cat_feat = torch.concat(select_feats, dim=-1)

        all_feat = self.linear_fusion(cat_feat)

        d_x, d_lst = self.decoder(all_feat, [2, 4, 6])
        d_lst_new = []
        for f in d_lst[::-1]:
            d_lst_new.append(f)
        return select_feats, d_lst_new

    def get_transform(self):
        return self.preprocess_train, self.preprocess_val


if __name__ == '__main__':
    model = CLIPDistillBaseline(1)
    # print(model)
    x = torch.randn(2, 3, 518, 518)
    result = model(x)
