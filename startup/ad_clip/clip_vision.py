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

'''
视觉引导prompt、
'''

state_level_normal_prompts = [
    '{}',
    'flawless {}',
    'perfect {}',
    'unblemished {}',
    '{} without flaw',
    '{} without defect',
    '{} without damage'
]

state_level_abnormal_prompts = [
    'damaged {}',
    '{} with flaw',
    '{} with defect',
    '{} with damage',
]
template_level_prompts = [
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
    'a photo of a large {}',
    'a photo of the large {}',
    'a photo of the {} for visual inspection',
    'a photo of a {} for visual inspection',
    'a photo of the {} for anomaly detection',
    'a photo of a {} for anomaly detection'
]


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

    # def forward(self, vision_features, class_object_lst):
    #     device = vision_features.device
    #     # vision_features (bs,vision_dim)
    #     # return (bs,2,ctx_dim)\
    #     ctx = self.ctx  # (n_ctx,ctx_dim)
    #     bias_vision = self.meta_net(vision_features)  # (batch,ctx_dim)
    #     bias_vision = bias_vision.unsqueeze(1)  # (batch,1,ctx_dim)
    #     ctx = ctx.unsqueeze(0)  # (1,n_ctx,ctx_dim)
    #
    #     bs, _, ctx_dim = bias_vision.shape
    #     _, n_ctx, _ = ctx.shape
    #
    #     # (1,n_ctx,ctx_dim) + (batch,1,ctx_dim) 视觉信息在每个token上加上偏置
    #     ctx = ctx.expand(bs, -1, -1)  # (bs,n_ctx,ctx_dim)
    #     bias_vision = bias_vision.expand(bs, n_ctx, -1)  # (bs, n_ctx, ctx_dim)
    #     ctx_shifted = ctx + bias_vision
    #     token_normal = []
    #     token_abnormal = []
    #     embedding_normals = []
    #     embedding_abnormals = []
    #     for idx, object in enumerate(class_object_lst):
    #         first_prompts_normal, first_prompts_abnormal = self.text_pooling(object, self.prompt_prefix)
    #         firts_prompts_normal_tokens = self.tokenizer(first_prompts_normal).to(device)
    #         first_prompts_abnormal_tokens = self.tokenizer(first_prompts_abnormal).to(device)
    #         with torch.no_grad():
    #             embedding_normal = self.clip_model_token_embedding(firts_prompts_normal_tokens).type(self.dtype)
    #             embedding_abnormal = self.clip_model_token_embedding(first_prompts_abnormal_tokens).type(self.dtype)
    #         normal_token_prefix = embedding_normal[:, :1, :]  # sos
    #         normal_token_suffix = embedding_normal[:, 1 + self.n_ctx:, :]  # init,eos
    #         abnormal_token_prefix = embedding_abnormal[:, :1, :]
    #         abnormal_token_suffix = embedding_abnormal[:, 1 + self.n_ctx:, :]
    #         normal_bs = normal_token_prefix.shape[0]
    #         abnormal_bs = abnormal_token_prefix.shape[0]
    #         prompts = []
    #         ctx_shifted_i_normal = ctx_shifted[idx, :, :].expand(normal_bs, -1, -1)  # (n_ctx,ctx_dim)
    #         ctx_shifted_i_abnormal = ctx_shifted[idx, :, :].expand(abnormal_bs, -1, -1)  # (n_ctx,ctx_dim)
    #         pts_normal = self.construct_prompts(ctx_shifted_i_normal, normal_token_prefix, normal_token_suffix)
    #         pts_abnormal = self.construct_prompts(ctx_shifted_i_abnormal, abnormal_token_prefix,
    #                                               abnormal_token_suffix)
    #         # pts_normal (normal_bs,n,ctx_dim)
    #         token_normal.append(firts_prompts_normal_tokens)
    #         token_abnormal.append(first_prompts_abnormal_tokens)
    #         embedding_normals.append(pts_normal)
    #         embedding_abnormals.append(pts_abnormal)
    #
    #     return token_normal, embedding_normals, token_abnormal, embedding_abnormals  # (class,normal_bs,n,ctx_dim)

    # def text_pooling(self, category, init_prompts):
    #
    #     normal_phrases = []
    #     abnormal_phrases = []
    #     for template_prompt in template_level_prompts:
    #         # normal prompts
    #         for normal_prompt in state_level_normal_prompts:
    #             phrase = template_prompt.format(normal_prompt.format(category))
    #             normal_phrases += [init_prompts + ' ' + phrase + '.']
    #
    #         # abnormal prompts
    #         for abnormal_prompt in state_level_abnormal_prompts:
    #             phrase = template_prompt.format(abnormal_prompt.format(category))
    #             abnormal_phrases += [init_prompts + ' ' + phrase + '.']
    #     return normal_phrases, abnormal_phrases
    #
    # def construct_prompts(self, ctx, prefix, suffix, label=None):
    #     # dim0 is either batch_size (during training) or n_cls (during testing)
    #     # ctx: context tokens, with shape of (dim0, n_ctx, ctx_dim)
    #     # prefix: the sos token, with shape of (n_cls, 1, ctx_dim)
    #     # suffix: remaining tokens, with shape of (n_cls, *, ctx_dim)
    #
    #     if label is not None:
    #         prefix = prefix[label]
    #         suffix = suffix[label]
    #
    #     prompts = torch.cat(
    #         [
    #             prefix,  # (dim0, 1, dim)
    #             ctx,  # (dim0, n_ctx, dim)
    #             suffix,  # (dim0, *, dim)
    #         ],
    #         dim=1,
    #     )
    #
    #     return prompts


class TextEncoder(nn.Module):
    def __init__(self, clip_model):
        super().__init__()
        self.transformer = clip_model.transformer
        self.positional_embedding = clip_model.positional_embedding
        self.ln_final = clip_model.ln_final
        self.text_projection = clip_model.text_projection
        self.dtype = clip_model.dtype

    def forward(self, prompts, tokenized_prompts):
        x = prompts + self.clip_model.positional_embedding.type(self.dtype)
        x = x.permute(1, 0, 2)  # NLD -> LND
        x, tokens = self.clip_model.transformer(x)
        x = x.permute(1, 0, 2)  # LND -> NLD
        x = self.clip_model.ln_final(x).type(self.dtype)

        # x.shape = [batch_size, n_ctx, transformer.width]
        # take features from the eot embedding (eot_token is the highest number in each sequence)
        x = x[torch.arange(x.shape[0]), tokenized_prompts.argmax(dim=-1)] @ self.clip_model.text_projection

        return x


class CLIPVision(nn.Module):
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
        # self.text_transformer = TextEncoder(self.clip_model)
        # self.text_transformer.eval()
        self.prompt_learner = PromptLearner(768, 768, self.clip_model.dtype, 7)
        self.dtype = self.clip_model.dtype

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
            image_features, patch_tokens = self.clip_model.encode_image(x, self.args.features_list)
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
        text_features / text_features.norm(dim=-1, keepdim=True)

        text_probs = image_features @ text_features.permute(0, 2, 1)
        text_probs = (text_probs / 0.07).softmax(-1)
        text_probs = text_probs[:, 0, 1]
        layers = [0, 1, 3, 5]
        # layers = [0, 1, 2, 3]
        anomaly_map_list = []
        for idx, patch_feature in enumerate(patch_tokens):
            if idx in layers:
                patch_feature = patch_feature / patch_feature.norm(dim=-1, keepdim=True)
                similarity, _ = self.compute_similarity(patch_feature, text_features[0])
                similarity_map = self.get_similarity_map(similarity[:, 1:, :], self.args.image_size)
                # anomaly_map = (similarity_map[..., 1] + 1 - similarity_map[..., 0]) / 2.0
                anomaly_map = torch.softmax(similarity_map, dim=-1)  # b h h 2
                anomaly_map_list.append(anomaly_map.permute(0, 3, 1, 2))
        return anomaly_map_list, text_probs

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
        prob_1 = image_features[:, :1, :] @ text_features.t()  # (B,1,768) @ (2,768)
        # image_features (B , 1370 ,768)
        #  prob1 (B , 1, 2)
        b, n_t, n_i, c = image_features.shape[0], text_features.shape[0], image_features.shape[1], image_features.shape[
            2]
        # B,2,1370,768
        feats = image_features.reshape(b, n_i, 1, c) * text_features.reshape(1, 1, n_t, c)  # 哈达玛积
        # feats = (B,1370,1,768)*(1,1,2,768) = (B,1370,2,768) * (B,1370,2,768) = (B,1370,2,768)
        similarity = feats.sum(-1)  # (B,1370,2)
        return (similarity / 0.07).softmax(-1), prob_1  # (B,1370,2) (B,1,2)

    def get_similarity_map(self, sm, shape):
        # sm (B,1369,2)  shape 518
        side = int(sm.shape[1] ** 0.5)  # 37
        sm = sm.reshape(sm.shape[0], side, side, -1).permute(0, 3, 1, 2)  # reshape (B,37,37,2) premute (B,2,37,37)
        sm = torch.nn.functional.interpolate(sm, shape, mode='bilinear')  # (B,2,518,518)
        sm = sm.permute(0, 2, 3, 1)
        return sm  # (B,518,518,2)


if __name__ == '__main__':
    x = torch.randn(4, 2, 128, 128)
    x = torch.softmax(x, dim=1)
    print(1)
