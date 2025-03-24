#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@File   : clip_bimodal_few_shot.py
@Author : WangFeng
@Date   : 2025/3/21 09:36
@Desc   : 
"""
import torch.nn as nn
import startup.ori_clip_model_resnet as CS_CLIP
from startup.ori_clip_model_resnet import Attention
import torch
from typing import List
import torch.nn.functional as F
import numpy as np


class CrossAttention(nn.Module):
    def __init__(self, D_t, D_v, num_heads=12):
        super().__init__()
        self.proj_vis = nn.Linear(D_v, D_t)  # 视觉特征投影到文本空间
        self.multihead_attn = nn.MultiheadAttention(D_t, num_heads, dropout=0.1)
        self.norm = nn.LayerNorm(D_t)
        self.norm1 = nn.LayerNorm(D_t)

    def forward(self, text, vis):
        # text: (B, S, T, D_t), vis: (B, D_v)
        B, S, T, D_t = text.shape
        vis_proj = self.proj_vis(vis).unsqueeze(1).unsqueeze(1)  # (B, 1, 1, D_t)
        vis_proj = self.norm1(vis_proj)
        # 重塑为注意力模块所需形状 (T*S, B, D_t)
        text_flat = text.reshape(B, S * T, D_t).transpose(0, 1)  # (S*T, B, D_t)
        vis_flat = vis_proj.expand(B, S, T, D_t).reshape(B, S * T, D_t).transpose(0, 1)  # (S*T, B, D_t)

        # 计算交叉注意力
        context, attn = self.multihead_attn(text_flat, vis_flat, vis_flat)
        context = context.transpose(0, 1).reshape(B, S, T, D_t)  # (B, S, T, D_t)

        # 残差连接
        output = self.norm(text + context)
        return output


class CrossAttention1(nn.Module):
    def __init__(self, D_t, D_v, num_heads=16):
        super().__init__()
        self.proj_vis = nn.Linear(D_v, D_t)  # 视觉特征投影到文本空间
        self.multihead_attn = nn.MultiheadAttention(D_t, num_heads, dropout=0.1)
        self.norm = nn.LayerNorm(D_t)
        self.norm1 = nn.LayerNorm(D_t)

    def forward(self, vis, text):
        # text: (B, S, T, D_t), vis: (B, D_v)
        # vis bs length vison
        # text bs 2 text
        b, l, vd = vis.shape
        _, _, td = text.shape
        text_proj = self.proj_vis(text)  # bs 2 vision
        text_proj = self.norm1(text_proj)

        # 重塑为注意力模块所需形状 (T*S, B, D_t)
        text_flat = vis.permute(1, 0, 2)
        vis_flat = text_proj.permute(1, 0, 2)
        # 计算交叉注意力
        context, attn = self.multihead_attn(text_flat, vis_flat, vis_flat)
        context = context.transpose(0, 1)

        # 残差连接
        output = self.norm(vis + context)
        return output


class BiDirectionalCrossAttention(nn.Module):
    def __init__(self):
        super(BiDirectionalCrossAttention, self).__init__()
        self.t2v = CrossAttention(768, 768)  # Text-to-Visual 交叉注意力
        self.v2t = CrossAttention1(1024, 768)  # Visual-to-Text 交叉注意力

    def t2v_forward(self, text_feat, visual_feat):
        """ 仅执行 Text-to-Visual 交叉注意力 """
        return self.t2v(text_feat, visual_feat)

    def v2t_forward(self, visual_feat, text_feat):
        """ 仅执行 Visual-to-Text 交叉注意力 """
        return self.v2t(visual_feat, text_feat)


class MultiLayerCrossAttention(nn.Module):
    def __init__(self, num_layers=3):
        super(MultiLayerCrossAttention, self).__init__()
        self.layers = nn.ModuleList([BiDirectionalCrossAttention() for _ in range(num_layers)])

    def forward(self, text_feat, visual_feat, layer_indices=[], mode="both"):
        """
        通过 layer_indices 指定哪些层执行计算
        - layer_indices: 需要执行的层的索引列表，例如 [0, 2] 代表第 0 层和第 2 层生效
        - mode: "t2v" 仅执行 Text-to-Visual, "v2t" 仅执行 Visual-to-Text, "both" 同时执行
        """
        for i in layer_indices:
            if i >= len(self.layers):
                raise ValueError(f"层索引 {i} 超出范围，最大支持 {len(self.layers) - 1} 层")

            layer = self.layers[i]

            if mode == "t2v":
                text_feat = layer.t2v_forward(text_feat, visual_feat)
            elif mode == "v2t":
                visual_feat = layer.v2t_forward(visual_feat, text_feat)
            else:  # 默认模式：同时进行 t2v 和 v2t
                text_feat = layer.t2v_forward(text_feat, visual_feat)
                visual_feat = layer.v2t_forward(visual_feat, text_feat)

        return text_feat, visual_feat


class BiModalPrompt(nn.Module):
    def __init__(self, text_learnable_length=4, learnable_depth=4, visual_learnable_length=4):
        super(BiModalPrompt, self).__init__()
        self.text_learnable_length = text_learnable_length
        self.learnable_depth = learnable_depth
        self.visual_learnable_length = visual_learnable_length
        self.visual_token = nn.Parameter(torch.randn(learnable_depth - 1, visual_learnable_length, 1024))
        self.learnable_embeds = nn.Parameter(torch.randn(learnable_depth, 2, text_learnable_length, 768))
        self.layer = [(5, 3), (11, 5), (17, 7), (23, 11)]
        self.t2v = CrossAttention(768, 768)
        self.v2t = CrossAttention1(1024, 768)
        self.BiAttention = MultiLayerCrossAttention()
        self.prompt_temp_l1 = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))


class BiModalCLIP(nn.Module):
    def __init__(self, device):
        super().__init__()
        self.device = device
        self.model, self.trans = CS_CLIP.load("CS-ViT-L/14@336px", device=self.device)
        self.model.eval()
        self.dtype = self.model.dtype
        self.tokenizer = CS_CLIP.tokenize
        self.embed_dim = 1024
        self.num_heads = 16
        self.prompt_learner = BiModalPrompt(7, 4, 7)
        self.set_model_surgery()

    '''
    bimodal model input: visual_token,visual_cls,text_token,text_cls
    
    '''

    def get_trans(self):
        return self.trans

    def set_model_surgery(self):
        if self.model.visual.attn == None:
            # apply architecture surgery on the last 6 blocks
            for i in range(1, 20):  # surgery 7, maskclip 2
                self.model.visual.attn = Attention(self.embed_dim, self.embed_dim, self.num_heads, True)
                self.model.visual.attn.qkv.weight.data = self.model.visual.transformer.resblocks[
                    -i].attn.in_proj_weight.clone()
                self.model.visual.attn.qkv.bias.data = self.model.visual.transformer.resblocks[
                    -i].attn.in_proj_bias.clone()
                self.model.visual.attn.proj.weight.data = self.model.visual.transformer.resblocks[
                    -i].attn.out_proj.weight.clone()
                self.model.visual.attn.proj.bias.data = self.model.visual.transformer.resblocks[
                    -i].attn.out_proj.bias.clone()
                self.model.visual.transformer.resblocks[-i].attn = self.model.visual.attn
        #     print('设置成功')
        # else:
        #     print('设置成功')

    def get_bimodal_feats_once(self, visual_feat):
        bs = visual_feat.shape[0]
        texts = ['a normal photo of object', 'a anomaly photo of object']
        extended_texts = [t + " " + "X " * self.prompt_learner.text_learnable_length for t in texts]
        batch_encoding = self.tokenizer(extended_texts).to(self.device)
        input_ids = batch_encoding
        replace_pos = self._locate_x_positions(input_ids)  # [B, L]
        embeddings = self.model.token_embedding(input_ids)
        return_vision_lst = []
        batch_indices = torch.arange(input_ids.size(0))[:, None].expand(-1, self.prompt_learner.text_learnable_length)
        new_embeddings = embeddings.clone()
        new_embeddings[batch_indices, replace_pos] = self.prompt_learner.learnable_embeds[0, :, :, :]
        embeddings = new_embeddings
        text_feat = self.model.positional_embedding.type(self.dtype) + embeddings  # bs 77 512
        text_feat = text_feat.permute(1, 0, 2)  # NLD -> LND
        l, n, d = text_feat.shape
        text_feat = text_feat.unsqueeze(1).expand(l, bs, n, d)
        text_feat = text_feat.contiguous().view(l, bs * n, d)

        visual_feat = self.model.visual.conv1(visual_feat)  # bs width grid grid
        flatten_visual_feat = visual_feat.view(visual_feat.shape[0], visual_feat.shape[1], -1)
        learnable_base = flatten_visual_feat.mean(dim=-1, keepdim=True)  # bs width grid * grid  -> bs width 1
        learnable_base = learnable_base.expand(-1, -1,
                                               self.prompt_learner.visual_learnable_length)  # bs width 1 -> bs width_learn_length
        visual_feat = visual_feat.reshape(visual_feat.shape[0], visual_feat.shape[1], -1)  # bs d l
        visual_feat = visual_feat.permute(0, 2, 1)  # bs l d
        learnable_base = learnable_base.permute(0, 2, 1)  # bs l d
        visual_feat = torch.cat(
            [self.model.visual.class_embedding.to(visual_feat.dtype) + torch.zeros(visual_feat.shape[0], 1,
                                                                                   visual_feat.shape[-1],
                                                                                   dtype=visual_feat.dtype,
                                                                                   device=visual_feat.device),
             visual_feat], dim=1)  # shape = [*, grid ** 2 + 1, width]
        pos = self.model.visual.positional_embedding.to(visual_feat.dtype)
        visual_feat = visual_feat + pos
        visual_feat = torch.cat([visual_feat, learnable_base], dim=1)  # bs learn_length+grid **2 + 1,width
        visual_feat = self.model.visual.ln_pre(visual_feat)

        visual_feat = visual_feat.permute(1, 0, 2)  # NLD -> LND
        self.set_model_surgery()
        v_cur, t_cur = 0, 0
        argmax_idx = batch_encoding.argmax(dim=-1)
        argmax_idx = argmax_idx.repeat(bs)
        replace_pos = replace_pos.repeat(bs, 1)
        text_feat_final, visual_feat_final = None, None
        for num, layer in enumerate(self.prompt_learner.layer):
            vth, tth = layer
            for lt in range(t_cur, tth + 1):
                text_feat = self.model.transformer.resblocks[lt](text_feat, lt)  # 77 2 768
            for lv in range(v_cur, vth + 1):
                visual_feat = self.model.visual.transformer.resblocks[lv](visual_feat, lv)
            v_cur = vth + 1
            t_cur = tth + 1
            if v_cur == 24:
                text_feat_final = text_feat
                visual_feat_final = visual_feat
                return_vision_lst.append(visual_feat_final)
                break
            text_feat = text_feat.permute(1, 0, 2)  # bs*2,77,768
            if isinstance(visual_feat, List):
                new, ori = visual_feat
                visual_feat = ori

            batch_indices = torch.arange(bs * 2)[:, None].expand(-1, self.prompt_learner.text_learnable_length)

            tmp = text_feat[batch_indices, replace_pos].clone()
            cur_learned_text = tmp
            cur_learned_text = cur_learned_text.view(bs, -1, tmp.shape[1], tmp.shape[-1])  # bs 2 length 768
            v = self.model.visual.ln_post(visual_feat[0])
            t = v @ self.model.visual.proj
            # cur_learned_text = self.prompt_learner.t2v(cur_learned_text, t)
            cur_learned_text, _ = self.prompt_learner.BiAttention(cur_learned_text, t, [num], 't2v')

            text_feat[batch_indices, replace_pos] = cur_learned_text.view(tmp.shape[0], -1, tmp.shape[-1])  #

            text_feat_cls = text_feat[torch.arange(text_feat.shape[0]), argmax_idx] @ self.model.text_projection  # 768
            text_feat_cls_new = text_feat_cls.reshape(bs, 2, text_feat_cls.shape[-1])  # 3 2 768
            text_feat = text_feat.permute(1, 0, 2)

            cur_learned_vision = visual_feat[-self.prompt_learner.visual_learnable_length:, :, :]  # length bs 1024
            cur_learned_vision = cur_learned_vision.permute(1, 0, 2)
            # cur_learned_vision = self.prompt_learner.v2t(cur_learned_vision, text_feat_cls_new)
            _, cur_learned_vision = self.prompt_learner.BiAttention(text_feat_cls_new, cur_learned_vision, [num], 'v2t')
            new_visual_feat = visual_feat.clone()
            new_visual_feat[-self.prompt_learner.visual_learnable_length:, :, :] = cur_learned_vision.permute(1, 0, 2)
            visual_feat_ = new_visual_feat
            visual_feat = [new, visual_feat_]
            if num != 0:
                return_vision_lst.append(visual_feat)

        text_feat_final = text_feat_final.permute(1, 0, 2)  # bs * 2 77 768
        text_feat_cls = text_feat_final[torch.arange(text_feat_final.shape[0]), argmax_idx] @ self.model.text_projection
        text_feat_cls = text_feat_cls.reshape(bs, 2, text_feat_cls.shape[-1])  # 3 2 768
        res = []
        for _new, _ori in return_vision_lst:
            v = self.model.visual.ln_post(_new)
            new_final = (v @ self.model.visual.proj)[:-self.prompt_learner.visual_learnable_length, :, :].permute(1,
                                                                                                                  0,
                                                                                                                  2)
            res.append(new_final)
        # bs 577(1+576) 768
        return res, text_feat_cls

    # def get_bimodal_feats(self, visual_feat):
    #     bs = visual_feat.shape[0]
    #     texts = ['a normal photo of object', 'a anomaly photo of object']
    #     extended_texts = [t + " " + "X " * self.prompt_learner.text_learnable_length for t in texts]
    #     batch_encoding = self.tokenizer(extended_texts).to(self.device)
    #     input_ids = batch_encoding
    #     replace_pos = self._locate_x_positions(input_ids)  # [B, L]
    #     embeddings = self.model.token_embedding(input_ids)
    #     layer_vision_lst = []
    #
    #     batch_indices = torch.arange(input_ids.size(0))[:, None].expand(-1, self.prompt_learner.text_learnable_length)
    #     new_embeddings = embeddings.clone()
    #     new_embeddings[batch_indices, replace_pos] = self.prompt_learner.learnable_embeds[0, :, :, :]
    #     embeddings = new_embeddings
    #     text_feat = self.model.positional_embedding.type(self.dtype) + embeddings  # bs 77 512
    #     text_feat = text_feat.permute(1, 0, 2)  # NLD -> LND
    #     l, n, d = text_feat.shape
    #     text_feat = text_feat.unsqueeze(1).expand(l, bs, n, d)
    #     text_feat = text_feat.contiguous().view(l, bs * n, d)
    #
    #     visual_feat = self.model.visual.conv1(visual_feat)  # bs width grid grid
    #     flatten_visual_feat = visual_feat.view(visual_feat.shape[0], visual_feat.shape[1], -1)
    #     learnable_base = flatten_visual_feat.mean(dim=-1, keepdim=True)  # bs width grid * grid  -> bs width 1
    #     learnable_base = learnable_base.expand(-1, -1,
    #                                            self.prompt_learner.visual_learnable_length)  # bs width 1 -> bs width_learn_length
    #     visual_feat = visual_feat.reshape(visual_feat.shape[0], visual_feat.shape[1], -1)  # bs d l
    #     visual_feat = visual_feat.permute(0, 2, 1)  # bs l d
    #     learnable_base = learnable_base.permute(0, 2, 1)  # bs l d
    #     visual_feat = torch.cat(
    #         [self.model.visual.class_embedding.to(visual_feat.dtype) + torch.zeros(visual_feat.shape[0], 1,
    #                                                                                visual_feat.shape[-1],
    #                                                                                dtype=visual_feat.dtype,
    #                                                                                device=visual_feat.device),
    #          visual_feat], dim=1)  # shape = [*, grid ** 2 + 1, width]
    #     pos = self.model.visual.positional_embedding.to(visual_feat.dtype)
    #     visual_feat = visual_feat + pos
    #     visual_feat = torch.cat([visual_feat, learnable_base], dim=1)  # bs learn_length+grid **2 + 1,width
    #     visual_feat = self.model.visual.ln_pre(visual_feat)
    #
    #     visual_feat = visual_feat.permute(1, 0, 2)  # NLD -> LND
    #     self.set_model_surgery()
    #     v_cur, t_cur = 0, 0
    #     argmax_idx = batch_encoding.argmax(dim=-1)
    #     argmax_idx = argmax_idx.repeat(bs)
    #     replace_pos = replace_pos.repeat(bs, 1)
    #     text_feat_final, visual_feat_final = None, None
    #     for num, layer in enumerate(self.prompt_learner.layer):
    #         vth, tth = layer
    #         for lt in range(t_cur, tth + 1):
    #             text_feat = self.model.transformer.resblocks[lt](text_feat)  # 77 2 768
    #         for lv in range(v_cur, vth + 1):
    #             visual_feat = self.model.visual.transformer.resblocks[lv](visual_feat)
    #         v_cur = vth + 1
    #         t_cur = tth + 1
    #         if v_cur == 24:
    #             text_feat_final = text_feat
    #             visual_feat_final = visual_feat
    #             layer_vision_lst.append(visual_feat_final[0].clone())
    #             break
    #         text_feat = text_feat.permute(1, 0, 2)  # bs*2,77,768
    #         if isinstance(visual_feat, List):
    #             ori_visual_feat = visual_feat.clone()
    #             new, ori = visual_feat
    #             visual_feat = ori
    #         cur_learned_text = self.prompt_learner.learnable_embeds[num + 1]  # 2 length 768
    #         batch_indices = torch.arange(bs * 2)[:, None].expand(-1, self.prompt_learner.text_learnable_length)
    #
    #         tmp = text_feat[batch_indices, replace_pos].clone()
    #         cur_learned_text = cur_learned_text.unsqueeze(0).expand(bs, cur_learned_text.shape[0],
    #                                                                 cur_learned_text.shape[1],
    #                                                                 cur_learned_text.shape[-1])  # bs 2 length 768
    #         cur_learned_text = cur_learned_text.view(tmp.shape[0], -1, tmp.shape[-1])
    #         cur_learned_text = cur_learned_text + tmp
    #         cur_learned_text = cur_learned_text.view(bs, -1, tmp.shape[1], tmp.shape[-1])  # bs 2 length 768
    #         t = visual_feat[0] @ self.model.visual.proj
    #         # cur_learned_text = self.prompt_learner.t2v(cur_learned_text, t)
    #         cur_learned_text, _ = self.prompt_learner.BiAttention(cur_learned_text, t, [num], 't2v')
    #
    #         text_feat[batch_indices, replace_pos] = cur_learned_text.view(tmp.shape[0], -1, tmp.shape[-1]) + tmp  #
    #
    #         text_feat_cls = text_feat[torch.arange(text_feat.shape[0]), argmax_idx] @ self.model.text_projection  # 768
    #         text_feat_cls_new = text_feat_cls.reshape(bs, 2, text_feat_cls.shape[-1])  # 3 2 768
    #         text_feat = text_feat.permute(1, 0, 2)
    #
    #         cur_learned_vision = self.prompt_learner.visual_token[num]  # length 1024
    #         cur_learned_vision = cur_learned_vision.unsqueeze(1)
    #         cur_learned_vision = cur_learned_vision.expand(cur_learned_vision.shape[0], bs,
    #                                                        cur_learned_vision.shape[-1])
    #         cur_learned_vision = cur_learned_vision + visual_feat[-self.prompt_learner.visual_learnable_length:, :,
    #                                                   :]  # length bs 1024
    #         cur_learned_vision = cur_learned_vision.permute(1, 0, 2)
    #         # cur_learned_vision = self.prompt_learner.v2t(cur_learned_vision, text_feat_cls_new)
    #         _, cur_learned_vision = self.prompt_learner.BiAttention(text_feat_cls_new, cur_learned_vision, [num], 'v2t')
    #         new_visual_feat = visual_feat.clone()
    #         new_visual_feat[-self.prompt_learner.visual_learnable_length:, :, :] = cur_learned_vision.permute(1, 0, 2)
    #         visual_feat_ = new_visual_feat
    #         visual_feat = (ori_visual_feat[0], visual_feat_)
    #         layer_vision_lst.append(visual_feat.clone())
    #
    #     text_feat_final = text_feat_final.permute(1, 0, 2)  # bs * 2 77 768
    #     text_feat_cls = text_feat_final[torch.arange(text_feat_final.shape[0]), argmax_idx] @ self.model.text_projection
    #     text_feat_cls = text_feat_cls.reshape(bs, 2, text_feat_cls.shape[-1])  # 3 2 768
    #     new_final, ori_final = visual_feat_final
    #     new_final = (new_final @ self.model.visual.proj)[:-self.prompt_learner.visual_learnable_length, :, :].permute(1,
    #                                                                                                                   0,
    #                                                                                                                   2)  # bs 577(1+576) 768
    #     return new_final, text_feat_cls

    # def get_bimodal_feats(self, visual_feat):
    #     bs = visual_feat.shape[0]
    #
    #     # 文本特征处理（新增梯度保留机制）
    #     texts = ['a normal photo of object', 'a anomaly photo of object']
    #     extended_texts = [t + " " + "X " * self.prompt_learner.text_learnable_length for t in texts]
    #     batch_encoding = self.tokenizer(extended_texts).to(self.device)
    #     replace_pos = self._locate_x_positions(batch_encoding)  # [B, L]
    #
    #     # 文本嵌入处理（增加维度检查）
    #     embeddings = self.model.token_embedding(batch_encoding)
    #     batch_indices = torch.arange(batch_encoding.size(0))[:, None].expand(-1,
    #                                                                          self.prompt_learner.text_learnable_length)
    #
    #     # 安全替换操作（避免inplace）
    #     # new_embeddings = torch.zeros_like(embeddings)
    #     new_embeddings = embeddings.clone()
    #     new_embeddings[batch_indices, replace_pos] = self.prompt_learner.learnable_embeds[0, :, :, :].clone()
    #
    #     text_feat = (self.model.positional_embedding.type(self.dtype) + new_embeddings).contiguous()
    #     text_feat = text_feat.permute(1, 0, 2).contiguous()  # NLD -> LND
    #     l, n, d = text_feat.shape
    #     text_feat = text_feat.unsqueeze(1).expand(l, bs, n, d).contiguous().view(l, bs * n, d)
    #
    #     # 视觉特征处理（显式梯度保留）
    #     with torch.autocast(device_type='cuda', dtype=torch.float32):
    #         visual_feat = self.model.visual.conv1(visual_feat)
    #         flatten_visual_feat = visual_feat.view(bs, visual_feat.shape[1], -1)
    #
    #     # 可学习基处理（维度对齐优化）
    #     learnable_base = flatten_visual_feat.mean(dim=-1, keepdim=True)
    #     learnable_base = learnable_base.expand(-1, -1, self.prompt_learner.visual_learnable_length)
    #
    #     # 特征拼接（使用安全cat代替视图操作）
    #     visual_feat = visual_feat.reshape(bs, visual_feat.shape[1], -1).permute(0, 2, 1).contiguous()
    #     learnable_base = learnable_base.permute(0, 2, 1).contiguous()
    #     class_embed = self.model.visual.class_embedding.to(visual_feat.dtype).expand(bs, 1, -1)
    #
    #     visual_feat = torch.cat([class_embed, visual_feat], dim=1).contiguous()
    #     pos = self.model.visual.positional_embedding.to(visual_feat.dtype)[:visual_feat.shape[1]]
    #     visual_feat = (visual_feat + pos).contiguous()
    #
    #     # 安全特征拼接（避免内存重叠）
    #     visual_feat = torch.cat([
    #         self.model.visual.ln_pre(visual_feat),
    #         self.model.visual.ln_pre(learnable_base)
    #     ], dim=1).permute(1, 0, 2).contiguous()
    #
    #     # 跨模态交互（显式梯度保留）
    #     v_cur, t_cur = 0, 0
    #     argmax_idx = batch_encoding.argmax(dim=-1).repeat(bs)
    #     replace_pos = replace_pos.repeat(bs, 1)
    #
    #     for num, layer in enumerate(self.prompt_learner.layer):
    #         vth, tth = layer
    #         # 文本处理分支（增加梯度检查点）
    #         with torch.autocast(device_type='cuda', dtype=torch.float32):
    #             for lt in range(t_cur, tth + 1):
    #                 text_feat = self.model.transformer.resblocks[lt](text_feat)
    #
    #             # 视觉处理分支（安全残差连接）
    #             # visual_feat_prev = visual_feat.clone()
    #             for lv in range(v_cur, vth + 1):
    #                 visual_feat = self.model.visual.transformer.resblocks[lv](visual_feat)
    #             # visual_feat = visual_feat + visual_feat_prev  # 显式残差连接
    #
    #         v_cur, t_cur = vth + 1, tth + 1
    #
    #         if v_cur >= 24:
    #             text_feat_final = text_feat.permute(1, 0, 2)
    #             visual_feat_final = visual_feat[0].permute(1, 0, 2)
    #             break
    #
    #         # 跨模态投影（维度对齐优化）
    #         text_feat_flat = text_feat.permute(1, 0, 2)
    #         cur_learned_text = self.prompt_learner.learnable_embeds[num + 1].expand(bs, -1, -1, -1)
    #         t_proj = visual_feat[0] @ self.model.visual.proj
    #
    #         # 安全特征替换（避免inplace）
    #         text_feat_update = text_feat_flat.clone()
    #         batch_indices = torch.arange(bs * 2)[:, None].expand(-1, self.prompt_learner.text_learnable_length)
    #         # tmp = self.prompt_learner.t2v(cur_learned_text, t_proj)  # 3 2 2 768
    #         tmp, _ = self.prompt_learner.BiAttention(cur_learned_text, t_proj, [num], 't2v')
    #         tmp = tmp.view(bs * 2, tmp.shape[-2], tmp.shape[-1]).clone()
    #         text_feat_update[batch_indices, replace_pos] = (tmp + text_feat_flat[batch_indices, replace_pos])
    #         # text_feat_update = text_feat_update.index_copy(1, replace_pos.flatten(),
    #         #                                                tmp + text_feat_flat.index_select(1, replace_pos.flatten()))
    #         text_feat = text_feat_update.permute(1, 0, 2).contiguous()
    #
    #         # 视觉特征更新（使用安全拼接）
    #         visual_feat_head = visual_feat[:-self.prompt_learner.visual_learnable_length, :, :].clone()
    #         cur_learned_vision = self.prompt_learner.visual_token[num].expand(bs, -1, -1)
    #         visual_feat = torch.cat([
    #             visual_feat_head,
    #             (cur_learned_vision.permute(1, 0, 2) + visual_feat[-self.prompt_learner.visual_learnable_length:, :, :])
    #         ], dim=0).contiguous()
    #
    #     # 最终投影（增加归一化）
    #     text_feat_cls = (text_feat_final[torch.arange(bs * 2), argmax_idx] @ self.model.text_projection).clone()
    #     text_feat_cls = F.normalize(text_feat_cls.reshape(bs, 2, -1), dim=-1)
    #
    #     visual_feat_final = (
    #         (visual_feat_final @ self.model.visual.proj)[:, :-self.prompt_learner.visual_learnable_length, :]).clone()
    #     return F.normalize(visual_feat_final, dim=-1), text_feat_cls

    def _locate_x_positions(self, input_ids: torch.Tensor) -> torch.Tensor:
        """定位需要替换的x token位置"""
        # x_token_id = self.tokenizer.encode("X", add_special_tokens=False)[0]
        x_token_id = self.tokenizer("X")[0][1]
        x_mask = (input_ids == x_token_id)
        positions = []

        # 逐样本处理
        for i in range(input_ids.size(0)):
            sample_x = torch.where(x_mask[i])[0]
            if len(sample_x) < self.prompt_learner.text_learnable_length:
                raise ValueError(
                    f"样本{i}中x数量不足（需要{self.prompt_learner.text_learnable_length}，实际{len(sample_x)}）")
            positions.append(sample_x[-self.prompt_learner.text_learnable_length:])  # 取末尾的L个x

        return torch.stack(positions)  # [B, L]

    def forward(self, x_inference, x_reference):
        new_final, text_feat_cls = self.get_bimodal_feats_once(x_inference)
        new_final_reference, _ = self.get_bimodal_feats_once(x_reference)
        return new_final, text_feat_cls, new_final_reference

    # def forward(self, x):
    #     return self.get_bimodal_feats(x)


if __name__ == '__main__':
    pass

    # class FocalCustomLoss(nn.Module):
    #     def __init__(self, alpha=0.25, gamma=2.0, reduction='mean'):
    #         """
    #         Focal Loss for pixel-wise classification.
    #         :param alpha: 平衡正负类别的权重因子，默认0.25
    #         :param gamma: 调节难易样本损失的衰减程度，默认2.0
    #         :param reduction: 计算方式，可选 'mean', 'sum', or 'none'
    #         """
    #         super(FocalCustomLoss, self).__init__()
    #         self.alpha = alpha
    #         self.gamma = gamma
    #         self.reduction = reduction
    #
    #     def forward(self, pred, target):
    #         """
    #         :param pred: 形状 (batch_size, 2, 224, 224)，已 softmax 归一化的概率
    #         :param target: 形状 (batch_size, 224, 224)，类别索引（0：正常，1：异常）
    #         :return: 计算后的 Focal Loss 值
    #         """
    #         # 1. 获取类别 1（异常）的概率
    #         if len(pred.shape) == 4:
    #             p_t = pred[:, 1, :, :]  # (batch_size, 224, 224)
    #         else:
    #             p_t = pred
    #
    #         # 2. 计算 focal loss 所需的 pt
    #         pt = p_t * target + (1 - p_t) * (1 - target)  # 如果 target=1，则用 p_t，否则用 (1 - p_t)
    #
    #         # 3. 计算 focal loss
    #         focal_weight = self.alpha * target + (1 - self.alpha) * (1 - target)  # 类别权重
    #         focal_weight = focal_weight * ((1 - pt) ** self.gamma)  # 重点关注困难样本
    #         loss = -focal_weight * torch.log(pt + 1e-8)  # 避免 log(0) 的数值错误
    #
    #         # 4. 计算最终 loss
    #         if self.reduction == 'mean':
    #             return loss.mean()
    #         elif self.reduction == 'sum':
    #             return loss.sum()
    #         else:
    #             return loss  # 'none' 时返回逐像素 loss
    #
    #
    #
    # from startup.utils import MVTecDataset, VisaDataset, FocalLoss, TripletLoss, evaluate, loss_function_2, \
    #     PairedInfoNCELoss, DualContrastiveLoss, loss_function_3, EnhancedDualLoss, BinaryDiceLoss
    #
    # torch.autograd.set_detect_anomaly(True)
    # loss, loss_1 = 0, 0
    x = torch.randn(3, 3, 336, 336)
    model = BiModalCLIP('cpu')
    x = model.get_bimodal_feats(x)
    # image_size = 334
    # model.prompt_learner.train()
    # loss_focal = FocalCustomLoss()
    # loss_dice = BinaryDiceLoss()
    # new_final_inference, text_feat_cls, new_final_reference = model(x, x)
    # new_final_inference = new_final_inference[:, 1:, :]  # bs 576 768
    # new_final_inference = new_final_inference / new_final_inference.norm(dim=-1, keepdim=True)
    #
    # new_final_reference = new_final_reference[:, 1:, :]  # bs 576 768
    # new_final_reference = new_final_reference / new_final_reference.norm(dim=-1, keepdim=True)
    #
    # side = int(new_final_reference.shape[1] ** 0.5)
    # visual_map = new_final_inference * new_final_reference  # bs 576 768
    # visual_map = visual_map.sum(-1, keepdims=True)  # bs 576 1
    # visual_map = torch.softmax(-visual_map, dim=-1)
    # visual_map = visual_map.permute(0, 2, 1).view(visual_map.shape[0], -1, side, side)
    # visual_map = torch.nn.functional.interpolate(visual_map, image_size, mode='bilinear')
    # visual_map = torch.softmax(visual_map, dim=1).squeeze(dim=1)
    #
    # new_final_inference_trans = new_final_inference.unsqueeze(2)  # bs 576 1 768
    # text_feat_cls = text_feat_cls.unsqueeze(1)  # bs 1 2 768
    #
    # text_feat_cls = text_feat_cls / text_feat_cls.norm(dim=-1, keepdim=True)
    # multimodal_map = new_final_inference_trans * text_feat_cls  # bs 576 2 768
    # multimodal_map = multimodal_map.sum(-1)
    # multimodal_map = (multimodal_map / 0.07).softmax(-1)  # bs 576 2
    # multimodal_map = multimodal_map.permute(0, 2, 1).view(multimodal_map.shape[0], -1, side, side)
    # multimodal_map = torch.nn.functional.interpolate(multimodal_map, image_size, mode='bilinear')
    # multimodal_map = torch.softmax(multimodal_map, dim=1)
    # # print(f'multimodal_map:{multimodal_map.shape}')
    # # print(f'visual_map:{visual_map.shape}')
    # gt = torch.zeros(1, 334, 334)
    # loss += loss_focal(multimodal_map, gt)
    # loss += loss_dice(multimodal_map[:, 1, :, :], gt)
    # loss_1 += loss_dice(visual_map, gt)
    # (loss + loss_1).backward()  # 计算梯度
    #
    # # print(tmp)
