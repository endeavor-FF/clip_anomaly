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

state_level_normal_prompts = [
    '{}',
    'flawless {}',
    '{} without defect',
    '{} without damage'
]
'''
    'perfect {}',
    'unblemished {}',
    '{} without flaw',
'''

state_level_abnormal_prompts = [
    'damaged {}',
    '{} with flaw',
    '{} with defect',
    '{} with damage',
]
template_level_prompts = [
    'a photo of a large {}',
    'a photo of the large {}',
    'a photo of the {} for visual inspection',
    'a photo of a {} for visual inspection',
    'a photo of the {} for anomaly detection',
    'a photo of a {} for anomaly detection'
]

import torch
import torch.nn as nn
import torch.nn.functional as F


class CrossAttention(nn.Module):
    def __init__(self, dim, num_heads):
        """
        初始化交叉注意力机制
        Args:
            dim: 输入特征的维度
            num_heads: 多头注意力的头数
        """
        super(CrossAttention, self).__init__()
        self.dim = dim
        self.num_heads = num_heads

        # 使用 PyTorch 内置的多头注意力机制
        self.multihead_attn = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads)

    def forward(self, query, key, value=None):
        """
        前向传播
        Args:
            query: 形状为 (batch_size, len1, dim)
            key: 形状为 (batch_size, len2, dim)
            value: 形状为 (batch_size, len2, dim)，如果未提供，则默认与 key 相同
        Returns:
            输出形状为 (batch_size, len1, dim)
        """
        if value is None:
            value = key  # 如果未提供 value，则默认与 key 相同

        # 将输入转置为 (seq_len, batch_size, dim) 格式
        query = query.transpose(0, 1)  # (len1, batch_size, dim)
        key = key.transpose(0, 1)  # (len2, batch_size, dim)
        value = value.transpose(0, 1)  # (len2, batch_size, dim)

        # 计算交叉注意力
        attn_output, _ = self.multihead_attn(query, key, value)  # (len1, batch_size, dim)

        # 转置回 (batch_size, len1, dim)
        attn_output = attn_output.transpose(0, 1)

        return attn_output


class LayerScale(nn.Module):
    def __init__(self, dim, init_values=1e-5, inplace=False):
        super().__init__()
        self.inplace = inplace
        self.gamma = nn.Parameter(init_values * torch.ones(dim))

    def forward(self, x):
        return x.mul_(self.gamma) if self.inplace else x * self.gamma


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
    def __init__(self, layers, dim=1792):
        super().__init__()
        self.resblocks = nn.ModuleList([
            ResidualAttentionBlock(
                dim, 8, None, 4.0, ls_init_value=None, act_layer=nn.GELU,
                norm_layer=LayerNorm,
                idx=idx)
            for idx in range(layers)
        ])

    def forward(self, x):
        idx = 0
        out_tokens = []
        for r in self.resblocks:
            idx += 1
            x = r(x)
            out_tokens.append(x[0])
            out_tokens.append(x[1])
        return x, out_tokens


class PromptLearner(nn.Module):
    def __init__(self, vis_dim, ctx_dim, dtype, n_ctx):
        super().__init__()
        self.dtype = dtype

        # self.meta_net = nn.Sequential(OrderedDict([("linear1", nn.Linear(vis_dim, vis_dim // 16)),
        #                                            ("relu", nn.ReLU(inplace=True)),
        #                                            ("linear2", nn.Linear(vis_dim // 16, ctx_dim))
        #                                            ]))
        '''
            ctx_init = 'god is a girl and boys'
            pmt = clip_model.tokenizer(ctx_init)
            pmt = [[49406,  1731,   533,   320,  1611,   537,  2034, 49407,     0,]]  tensor(1,77)
            pmt[0] = sos
            pmt.argmax(dim=-1) = 49407 eos
        '''
        ctx_vectors = torch.empty(n_ctx, ctx_dim, dtype=self.dtype)  #
        nn.init.normal_(ctx_vectors, std=0.02)
        self.prompt_prefix = " ".join(["X"] * n_ctx)
        self.n_ctx = n_ctx
        print(f'Initial context: "{self.prompt_prefix}"')
        print(f"Number of context words (tokens): {n_ctx}")
        self.ctx_normal = nn.Parameter(ctx_vectors)
        self.ctx_anomaly = nn.Parameter(ctx_vectors)


class LinearWithDropout(nn.Module):
    def __init__(self, in_features, out_features, dropout_prob=0.5):
        super(LinearWithDropout, self).__init__()
        # 定义线性层
        self.linear = nn.Sequential(
            nn.Linear(in_features, 1024),  # 输入到瓶颈层
            nn.ReLU(),  # ReLU 激活函数
            nn.Linear(1024, out_features)  # 瓶颈层到输出层
        )
        # 定义Dropout层
        self.dropout = nn.Dropout(dropout_prob)

    def forward(self, x):
        # 先进行线性变换，再进行Dropout操作
        x = self.linear(x)
        x = self.dropout(x)
        return x


class MRKD4AD(nn.Module):
    def __init__(self, args):
        super().__init__()
        img_size = args.image_size
        # img_size = 518
        scales = (2, 999)
        self.args = args
        device = args.device
        # device = 'cpu'
        self.clip_model, self.preprocess_train, self.preprocess_val = open_clip.create_model_and_transforms(
            'ViT-L-14-336', img_size=img_size, pretrained='openai', scales=scales
        )
        self.clip_model.eval()
        self.tokenizer = open_clip.get_tokenizer('ViT-L-14-336')
        self.device = device
        self.dtype = self.clip_model.dtype
        self.decoder = Decoder(4)
        self.linear_fusion = LinearWithDropout(4 * 1792, 1792)
        self.prompt_learner = PromptLearner(768, 768, self.clip_model.dtype, 12)

    def multimodal_fusion_module(self, pre_vision_feature, post_vision_feature, text_feature):
        '''

        Parameters
        ----------
        pre_vision_feature (b,1370,1024)
        post_vision_feature  (b,1370,768)
        text_feature (b,2,768)

        Returns
        -------

        '''
        b, lt, d2 = text_feature.shape
        _, lv, d1 = pre_vision_feature.shape
        post_vision_feature = post_vision_feature.unsqueeze(dim=2)
        text_feature = text_feature.unsqueeze(dim=1)
        Psi = post_vision_feature * text_feature  # (b 1370 2 768)
        Psi_a = Psi[:, :, 1, :]
        Psi_n = Psi[:, :, 0, :]
        sub_p = Psi_a - Psi_n  # b 1370 768
        return torch.concat([pre_vision_feature, sub_p], dim=-1)  # b 1370 1792

    def text_encoder(self, token_normal, embedding_normals, token_abnormal, embedding_abnormals):
        bs = len(token_normal)
        bs_text_feature = []
        for idx in range(bs):
            emb_normal = embedding_normals[idx]
            emb_abnormal = embedding_abnormals[idx]

            x = emb_normal + self.clip_model.positional_embedding.type(self.dtype)
            x = x.permute(1, 0, 2)  # NLD -> LND
            x, tokens = self.clip_model.transformer(x)
            x = x.permute(1, 0, 2)  # LND -> NLD
            x = self.clip_model.ln_final(x).type(self.dtype)

            # x.shape = [batch_size, n_ctx, transformer.width]
            # take features from the eot embedding (eot_token is the highest number in each sequence)
            x = x[torch.arange(x.shape[0]), token_normal[idx].argmax(dim=-1)] @ self.clip_model.text_projection

            emb_normal = x
            # emb_abnormal = self.text_transformer(emb_normal, token_normal[idx])
            x = emb_abnormal + self.clip_model.positional_embedding.type(self.dtype)
            x = x.permute(1, 0, 2)  # NLD -> LND
            x, tokens = self.clip_model.transformer(x)
            x = x.permute(1, 0, 2)  # LND -> NLD
            x = self.clip_model.ln_final(x).type(self.dtype)

            # x.shape = [batch_size, n_ctx, transformer.width]
            # take features from the eot embedding (eot_token is the highest number in each sequence)
            x = x[torch.arange(x.shape[0]), token_abnormal[idx].argmax(dim=-1)] @ self.clip_model.text_projection

            emb_abnormal = x
            # emb_abnormal = self.text_transformer(emb_abnormal, token_abnormal[idx])
            emb_normal = torch.mean(emb_normal, dim=0, keepdim=True)  # (1,dim)
            emb_abnormal = torch.mean(emb_abnormal, dim=0, keepdim=True)  # (1,dim)
            text_feature = torch.cat([emb_normal, emb_abnormal], dim=0)
            bs_text_feature.append(text_feature)
        return torch.stack(bs_text_feature)

    def forward(self, x, augment_x):
        with torch.no_grad():
            # self.args.features_list
            image_features, post_patch_tokens, ori_patch_tokens = self.clip_model.encode_image(x, [6, 12, 18, 24])
            image_aug_features, post_patch_tokens_aug, ori_patch_tokens_aug = self.clip_model.encode_image(augment_x,
                                                                                                           [6, 12, 18,
                                                                                                            24])

            # image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        # print(f'{image_features.shape}_{class_labels}')
        # cls
        vision_features = image_features[:, 0, :].squeeze(dim=1)
        device = vision_features.device

        token_normal = []
        token_abnormal = []
        embedding_normals = []
        embedding_abnormals = []
        first_prompts_normal, first_prompts_abnormal = self.text_pooling(self.prompt_learner.prompt_prefix)
        firts_prompts_normal_tokens = self.tokenizer(first_prompts_normal).to(device)
        first_prompts_abnormal_tokens = self.tokenizer(first_prompts_abnormal).to(device)
        with torch.no_grad():
            embedding_normal = self.clip_model.token_embedding(firts_prompts_normal_tokens).type(self.dtype)
            embedding_abnormal = self.clip_model.token_embedding(first_prompts_abnormal_tokens).type(self.dtype)
        normal_token_prefix = embedding_normal[:, :1, :]  # sos
        normal_token_suffix = embedding_normal[:, 1 + self.prompt_learner.n_ctx:, :]  # init,eos
        abnormal_token_prefix = embedding_abnormal[:, :1, :]
        abnormal_token_suffix = embedding_abnormal[:, 1 + self.prompt_learner.n_ctx:, :]

        pts_normal = self.construct_prompts(self.prompt_learner.ctx_normal.unsqueeze(dim=0), normal_token_prefix,
                                            normal_token_suffix)
        pts_abnormal = self.construct_prompts(self.prompt_learner.ctx_anomaly.unsqueeze(dim=0),
                                              abnormal_token_prefix,
                                              abnormal_token_suffix)
        # pts_normal (normal_bs,n,ctx_dim)
        token_normal.append(firts_prompts_normal_tokens)
        token_abnormal.append(first_prompts_abnormal_tokens)
        embedding_normals.append(pts_normal)
        embedding_abnormals.append(pts_abnormal)
        text_features = self.text_encoder(token_normal, embedding_normals, token_abnormal, embedding_abnormals)
        # text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        '''
            ori_patch_tokens[0] : layer_6_ori  ✅
            ori_patch_tokens[1] : layer_12_new  ✅
            ori_patch_tokens[2] : layer_12_ori
            ori_patch_tokens[3] : layer_18_new ✅
            ori_patch_tokens[4] : layer_18_ori
            ori_patch_tokens[5] : layer_24_new ✅
            ori_patch_tokens[6] : layer_24_ori

        '''
        selected_layer = [0, 1, 3, 5]
        ori_patch_tokens_s = []  # 1 , 2, 3, 4
        post_patch_tokens_s = []
        for num in range(len(ori_patch_tokens)):
            if num in selected_layer:
                ori_patch_tokens_s.append(ori_patch_tokens[num])  # 1370 b 1024
                post_patch_tokens_s.append(post_patch_tokens[num])

        aug_lst = []
        for num in range(len(post_patch_tokens_aug)):
            if num in selected_layer:
                aug_lst.append(post_patch_tokens_aug[num][:, 1:, :])

        multi_layer_fusions = []
        for pre, post in zip(ori_patch_tokens_s, post_patch_tokens_s):
            tmp = self.multimodal_fusion_module(pre, post, text_features)
            multi_layer_fusions.append(tmp)

        concat_fusion_feature = torch.concat(multi_layer_fusions, dim=-1)  # 4 * 1792
        ocbe = self.linear_fusion(concat_fusion_feature)
        r_x, r_patch_tokens = self.decoder(ocbe)
        de_features = []
        selected_layer_r = [0, 2, 4, 6]
        for num in range(len(r_patch_tokens)):
            if num in selected_layer_r:
                de_features.append(r_patch_tokens[num])  # 4 3 2 1
        result = []
        for num in range(len(de_features)):
            result.append((de_features[num], multi_layer_fusions[-(num + 1)]))

        return result, aug_lst, text_features, post_patch_tokens

    def get_transform(self):
        return self.preprocess_train, self.preprocess_val

    def text_pooling(self, init_prompts):

        normal_phrases = [init_prompts + ' ' + 'a good photo of object' + '.']
        abnormal_phrases = [init_prompts + ' ' + 'a damaged photo of object' + '.']

        return normal_phrases, abnormal_phrases

    def construct_prompts(self, ctx, prefix, suffix, label=None):
        # dim0 is either batch_size (during training) or n_cls (during testing)
        # ctx: context tokens, with shape of (dim0, n_ctx, ctx_dim)
        # prefix: the sos token, with shape of (n_cls, 1, ctx_dim)
        # suffix: remaining tokens, with shape of (n_cls, *, ctx_dim)

        if label is not None:
            prefix = prefix[label]
            suffix = suffix[label]

        prompts = torch.cat(
            [
                prefix,  # (dim0, 1, dim)
                ctx,  # (dim0, n_ctx, dim)
                suffix,  # (dim0, *, dim)
            ],
            dim=1,
        )

        return prompts


#
if __name__ == '__main__':
    model = CLIPDistill4AD(1)
    print(model)
    x = torch.randn(6, 3, 518, 518)
    result = model(x, x)
