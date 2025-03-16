#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@File   : clip_vision.py
@Author : WangFeng
@Date   : 2025/1/17 15:00
@Desc   :
"""
import torch.nn as nn
from startup import open_clip
from collections import OrderedDict
import torch
import torch.nn.functional as F
import numpy as np
from .clip_distillation import Decoder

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

'''
'a cropped photo of the {}',
    'a cropped photo of a {}',
    'a close-up photo of a {}',
    'a close-up photo of the {}',
    'a bright photo of a {}',
    'a bright photo of the {}',
    'a dark photo of the {}',
    'a dark photo of a {}',
    'a jpeg corrupted photo of a {}',
    'a jpeg corrupted photo of the {}',
    'a blurry photo of the {}',
    'a blurry photo of a {}',
    'a photo of a {}',
    'a photo of the {}',
    'a photo of a small {}',
    'a photo of the small {}',
'''


class UnifiedPRepair(nn.Module):
    def __init__(self, dim=768, num_heads=8):
        super().__init__()

        # 统一的多头注意力层
        self.unified_attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        # 修复层
        self.repair_mlp = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.ReLU(inplace=True),
            nn.Linear(dim * 2, dim),
            nn.ReLU(inplace=True),
        )
        self.norm = nn.LayerNorm(dim)

    def forward(self, img_feats, text_feats):
        """
        输入:
            img_feats: (b,1370,768)
            text_feats: (b,2,768) → [异常描述, 正常描述]
        输出:
            repaired_feats: (b,37,37,768)
        """
        b, n, c = img_feats.shape
        img_flat = img_feats

        # 分离并投影异常/正常文本特征
        normal_text = text_feats[:, 0:1, :]  # (b,1,768)
        abnormal_text = text_feats[:, 1:2, :]  # (b,1,768)

        # 合并文本特征为 (b,2,768)
        # combined_text = torch.cat([normal_text, abnormal_text], dim=1)

        # 统一注意力计算（图像作为Query，合并文本作为Key/Value）
        attn_output, attn_weights = self.unified_attn(
            query=img_flat,
            key=abnormal_text,
            value=abnormal_text
        )  # attn_output: (b,1369,768), attn_weights: (b,1369,2)

        # 从注意力权重中分离异常/正常响应
        # normal_attn = attn_weights[:, :, 0]  # (b,1369) → 对异常文本的注意力
        # abnormal_attn = attn_weights[:, :, 1]  # (b,1369) → 对正常文本的注意力

        # 计算修复权重（对比异常与正常注意力）
        # repair_weight = torch.sigmoid(abnormal_attn - normal_attn).unsqueeze(-1)  # (b,1369,1)

        # 特征修复（仅使用异常文本引导）
        abnormal_text_expanded = abnormal_text.expand(-1, n, -1)  # (b,1369,768)
        fused_feats = torch.cat([img_flat, abnormal_text_expanded], dim=-1)
        repaired_feats_flat = self.repair_mlp(fused_feats)

        # 加权融合
        # final_feats_flat = img_flat + repair_weight * repaired_feats_flat
        return self.norm(repaired_feats_flat).view(b, n, c)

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


class RepairLearner(nn.Module):

    def __init__(self, dim_v, dim_t, dim_out, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim_out // num_heads
        self.dim_out = dim_out

        self.scale = qk_scale or dim_out ** -0.5

        self.q_proj_pre = nn.Conv1d(dim_t, dim_out, kernel_size=1)
        self.k_proj_pre_1 = nn.Conv1d(dim_v, dim_out, kernel_size=1)
        self.v_proj_pre_1 = nn.Conv1d(dim_v, dim_out, kernel_size=1)
        self.proj_post_t = nn.Conv1d(dim_out, dim_out, kernel_size=1)

        self.prompt_temp_l1 = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        self.beta_t = 1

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
        B1, N1, C1 = F_t.shape  # 文本
        B2, N2, C2 = F_s.shape  # 多层视觉中其中一层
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


class PromptLearner(nn.Module):
    def __init__(self, vis_dim, ctx_dim, dtype, n_ctx):
        super().__init__()
        self.dtype = dtype

        self.meta_net = nn.Sequential(OrderedDict([("linear1", nn.Linear(vis_dim, vis_dim // 16)),
                                                   ("relu", nn.ReLU(inplace=True)),
                                                   ("linear2", nn.Linear(vis_dim // 16, ctx_dim))
                                                   ]))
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
        self.ctx = nn.Parameter(ctx_vectors)


class CLIPVisionWithRepair(nn.Module):
    def __init__(self, args):
        super().__init__()
        img_size = args.image_size
        scales = (2, 999)
        self.args = args
        device = args.device
        self.clip_model, self.preprocess_train, self.preprocess_val = open_clip.create_model_and_transforms(
            'ViT-L-14-336', img_size=img_size, pretrained='openai', scales=scales
        )
        self.clip_model.eval()
        self.tokenizer = open_clip.get_tokenizer('ViT-L-14-336')
        self.device = device
        self.prompt_learner = PromptLearner(768, 768, self.clip_model.dtype, 7)
        self.dtype = self.clip_model.dtype
        self.repair_learner = RepairLearner(768, 768, 768)
        self.repair_decoder = Decoder(1, 768)

    def get_transform(self):
        return self.preprocess_train, self.preprocess_val

    def text_pooling(self, category, init_prompts):

        normal_phrases = []
        abnormal_phrases = []
        for template_prompt in template_level_prompts:
            # normal prompts
            for normal_prompt in state_level_normal_prompts:
                phrase = template_prompt.format(normal_prompt.format(category))
                normal_phrases += [init_prompts + ' ' + phrase + '.']

            # abnormal prompts
            for abnormal_prompt in state_level_abnormal_prompts:
                phrase = template_prompt.format(abnormal_prompt.format(category))
                abnormal_phrases += [init_prompts + ' ' + phrase + '.']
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

    def forward(self, x, class_labels):
        with torch.no_grad():
            image_features, patch_tokens, _ = self.clip_model.encode_image(x, self.args.features_list)
            image_features / image_features.norm(dim=-1, keepdim=True)
        # print(f'{image_features.shape}_{class_labels}')
        # cls
        vision_features = image_features[:, 0, :].squeeze(dim=1)
        device = vision_features.device
        # vision_features (bs,vision_dim)
        # return (bs,2,ctx_dim)\
        ctx = self.prompt_learner.ctx  # (n_ctx,ctx_dim)
        bias_vision = self.prompt_learner.meta_net(vision_features)  # (batch,ctx_dim)
        bias_vision = bias_vision.unsqueeze(1)  # (batch,1,ctx_dim)
        ctx = ctx.unsqueeze(0)  # (1,n_ctx,ctx_dim)

        bs, _, ctx_dim = bias_vision.shape
        _, n_ctx, _ = ctx.shape

        # (1,n_ctx,ctx_dim) + (batch,1,ctx_dim) 视觉信息在每个token上加上偏置
        ctx = ctx.expand(bs, -1, -1)  # (bs,n_ctx,ctx_dim)
        bias_vision = bias_vision.expand(bs, n_ctx, -1)  # (bs, n_ctx, ctx_dim)
        ctx_shifted = ctx + bias_vision
        token_normal = []
        token_abnormal = []
        embedding_normals = []
        embedding_abnormals = []
        for idx, object in enumerate(class_labels):
            first_prompts_normal, first_prompts_abnormal = self.text_pooling(object, self.prompt_learner.prompt_prefix)
            firts_prompts_normal_tokens = self.tokenizer(first_prompts_normal).to(device)
            first_prompts_abnormal_tokens = self.tokenizer(first_prompts_abnormal).to(device)
            with torch.no_grad():
                embedding_normal = self.clip_model.token_embedding(firts_prompts_normal_tokens).type(self.dtype)
                embedding_abnormal = self.clip_model.token_embedding(first_prompts_abnormal_tokens).type(self.dtype)
            normal_token_prefix = embedding_normal[:, :1, :]  # sos
            normal_token_suffix = embedding_normal[:, 1 + self.prompt_learner.n_ctx:, :]  # init,eos
            abnormal_token_prefix = embedding_abnormal[:, :1, :]
            abnormal_token_suffix = embedding_abnormal[:, 1 + self.prompt_learner.n_ctx:, :]
            normal_bs = normal_token_prefix.shape[0]
            abnormal_bs = abnormal_token_prefix.shape[0]
            prompts = []
            ctx_shifted_i_normal = ctx_shifted[idx, :, :].expand(normal_bs, -1, -1)  # (n_ctx,ctx_dim)
            ctx_shifted_i_abnormal = ctx_shifted[idx, :, :].expand(abnormal_bs, -1, -1)  # (n_ctx,ctx_dim)
            pts_normal = self.construct_prompts(ctx_shifted_i_normal, normal_token_prefix, normal_token_suffix)
            pts_abnormal = self.construct_prompts(ctx_shifted_i_abnormal, abnormal_token_prefix,
                                                  abnormal_token_suffix)
            # pts_normal (normal_bs,n,ctx_dim)
            token_normal.append(firts_prompts_normal_tokens)
            token_abnormal.append(first_prompts_abnormal_tokens)
            embedding_normals.append(pts_normal)
            embedding_abnormals.append(pts_abnormal)
        text_features = self.text_encoder(token_normal, embedding_normals, token_abnormal, embedding_abnormals)
        # text_features / text_features.norm(dim=-1, keepdim=True)

        text_probs = image_features @ text_features.permute(0, 2, 1)

        '''
        text_features:torch.Size([6, 2, 768])
        text_probs:torch.Size([6, 1370, 2])
        '''

        text_probs = (text_probs / 0.07).softmax(-1)
        text_probs = text_probs[:, 0, 1]
        layers = [0, 1, 3, 5]
        # layers = [0, 1, 2, 3]
        anomaly_map_list = []

        '''
        patch_tokens_0:torch.Size([6, 1370, 768])
        patch_tokens_len:7
        '''
        anomaly_diff_score = []
        patch_token_selected = []
        for idx, patch_feature in enumerate(patch_tokens):
            if idx in layers:
                patch_token_selected.append(patch_feature)
                # patch_feature_norm = patch_feature / patch_feature.norm(dim=-1, keepdim=True)
                similarity, _ = self.compute_similarity(patch_feature, text_features)  # (B,1370,2)
                similarity_map = self.get_similarity_map(similarity[:, 1:, :], self.args.image_size)
                anomaly_map = torch.softmax(similarity_map, dim=-1)  # b h h 2
                anomaly_map_list.append(anomaly_map.permute(0, 3, 1, 2))

                # diff_logits_mean = torch.mean(diff_logits, dim=-1)
                # diff_logits_std = torch.std(diff_logits, dim=-1)
                # scores = self.repair_learner.channel_linear(diff_logits).squeeze(-1)
                #
                # side = int(scores.shape[1] ** 0.5)
                # logits_inter = torch.nn.functional.interpolate(scores.reshape(scores.shape[0], 1, side, side),
                #                                                self.args.image_size,
                #                                                mode='bilinear').reshape(scores.shape[0], -1)
                # anomaly_diff_score.append(
                #     torch.sigmoid(logits_inter).reshape(logits_inter.shape[0], self.args.image_size,
                #                                         self.args.image_size))

        mean_patch_feature = torch.mean(torch.stack(patch_token_selected), dim=0, keepdim=False)
        '''
        clip 视觉特征在预训练阶段已经和文本对齐，
        目前阶段：
             -正常：多层特征与异常特征相似度为0 正常特征相似度为1
             -异常：多层也正与异常特征向思维为1 异常特征相似度为0
        修复阶段:
             -正常：
               -修复前：视觉特征与文本特征的相似度 （b 1370 2）
               -修复后：视觉特征
             -异常：
               -修复前：
               -修复后：
        '''

        fusion_feature = self.repair_learner(mean_patch_feature, text_features)
        _, patch_feature_repair = self.repair_decoder(fusion_feature)
        patch_feature_repair_1 = patch_feature_repair[-1]
        # print(patch_feature_repair)
        # pair_feats = (mean_patch_feature, patch_feature_repair)  # (b,1370,768)
        patch_map = self.compute_similarity_embedding(mean_patch_feature, text_features)
        repair_patch_map = self.compute_similarity_embedding(patch_feature_repair_1, text_features)

        feat_orig_norm = F.normalize(patch_map, p=2, dim=-1)
        feat_rec_norm = F.normalize(repair_patch_map, p=2, dim=-1)
        cos_sim = torch.sum(feat_orig_norm * feat_rec_norm, dim=-1)[:, 1:]  # 点积 (b 1370)
        side = int(cos_sim.shape[-1] ** 0.5)
        cos_sim = cos_sim.reshape(-1, 1, side, side)
        cos_sim_map = torch.nn.functional.interpolate(cos_sim, self.args.image_size, mode='bilinear')
        cos_sim_map = cos_sim_map.squeeze(dim=1)  # 异常区域的相似度为 -1 正常区域的相似度为 1
        return anomaly_map_list, text_probs, cos_sim_map  # (b 518 518)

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

    def compute_similarity(self, image_features, text_features, t=2):
        '''

         image_features b 1370 768
         text_features b 2 768
        -------

        '''
        prob_1 = image_features[:, :1, :] @ text_features.permute(0, 2, 1)  # (B,1,768) @ (b,768,2) -> b 1 2
        b, n_t, n_i, c = image_features.shape[0], text_features.shape[1], image_features.shape[1], image_features.shape[
            2]
        feats = image_features.reshape(b, n_i, 1, c) * text_features.reshape(b, 1, n_t, c)  # 哈达玛积
        similarity = feats.sum(-1)  # (B,1370,2)
        # print(f'similarity:{similarity.shape}') # similarity:torch.Size([b, 1370, 2])
        return (similarity / 0.07).softmax(-1), prob_1  # (B,1370,2) (B,1,2)

    def get_similarity_map(self, sm, shape):
        # sm (B,1369,2)  shape 518
        side = int(sm.shape[1] ** 0.5)  # 37
        sm = sm.reshape(sm.shape[0], side, side, -1).permute(0, 3, 1, 2)  # reshape (B,37,37,2) premute (B,2,37,37)
        sm = torch.nn.functional.interpolate(sm, shape, mode='bilinear')  # (B,2,518,518)
        sm = sm.permute(0, 2, 3, 1)
        return sm  # (B,518,518,2)

    def compute_similarity_embedding(self, image_features, text_features, t=2):
        '''

         image_features b 1370 768
         text_features b 2 768
        -------
        '''
        b, n_t, n_i, c = image_features.shape[0], text_features.shape[1], image_features.shape[1], image_features.shape[
            2]
        feats = image_features.reshape(b, n_i, 1, c) * text_features.reshape(b, 1, n_t, c)  # 哈达玛积
        similarity = feats[:, :, 1, :]  # (B,1370,768)
        # print(f'similarity:{similarity.shape}') # similarity:torch.Size([b, 1370, 2])
        return similarity  # [b,1370,768]

# if __name__ == '__main__':
#     x = torch.randn(4, 2, 128, 128)
#     x = torch.softmax(x, dim=1)
#     print(1)
