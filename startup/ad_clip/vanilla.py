#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@File   : vanilla.py
@Author : WangFeng
@Date   : 2025/1/15 15:36
@Desc   : 
"""
from loguru import logger
import torch.nn as nn
from typing import OrderedDict
import torch
import numpy as np
from torch.nn import functional as F
from .. import ori_clip_models as open_clip

tokenizer = open_clip.tokenizer
state_level_normal_prompts = [
    '{}',
    'perfect {}',
    'unblemished {}',
    '{} without flaw',
    '{} without defect',
    '{} without damage'

]

'''
    'perfect {}',
    'unblemished {}',
    '{} without flaw',
    '{} without defect',
    '{} without damage'
'''
state_level_abnormal_prompts = [
    '{} with damage',
    '{} with flaw',
    '{} with defect',
    '{} with damage',

]
'''
    '{} with flaw',
    '{} with defect',
    '{} with damage',
'''
template_level_prompts = [
    'a photo of a {} for visual inspection',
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

'''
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
'''


class TextEncoder(nn.Module):
    def __init__(self, clip_model):
        super().__init__()
        self.text_transformer = clip_model.transformer
        self.positional_embedding = clip_model.positional_embedding
        self.ln_final = clip_model.ln_final
        self.text_projection = clip_model.text_projection


class Vanilla(nn.Module):
    def __init__(self, args, device):
        super().__init__()
        # args.clip_model ViT-L-14-336
        # args.image_size
        # clip_pretrained openai
        scales = args.scales
        self.precision = 'fp32'
        self.scales_switch = args.scales_switch
        img_size = args.image_size
        if not args.scales_switch:
            scales = (999,)
        self.out_size_h = args.resolution
        self.out_size_w = args.resolution
        self.args = args
        self.clip_model, _, self.preprocess = open_clip.create_model_and_transforms(
            args.clip_model, img_size=img_size, pretrained=args.clip_pretrained, scales=scales
        )
        self.clip_model.eval()
        self.tokenizer = open_clip.get_tokenizer(args.clip_model)
        self.device = device
        self.masks = self.clip_model.visual.masks if args.scales_switch else None
        self.scale_begin_indx = self.clip_model.visual.scale_begin_indx if args.scales_switch else None
        if self.scales_switch:
            logger.info("\n当前执行winclip")
        else:
            logger.info("\n当前执行clip手术")

    def forward(self, image, category):
        am_np_list = []
        with torch.no_grad():
            # (2,768)
            text_features = self.build_text_feature_gallery(category)
            text_features / text_features.norm(dim=-1, keepdim=True)
            text_features = text_features.unsqueeze(dim=0)
            if not self.scales_switch:
                # (B,1+1369,768) (B,1+1369,1024)
                image_features, patch_tokens, _ = self.clip_model.encode_image(
                    image, self.args.features_list
                )
                image_features = image_features / image_features.norm(dim=-1, keepdim=True)
                text_probs = image_features @ text_features.permute(0, 2, 1)
                text_probs = (text_probs / 0.07).softmax(-1)
                text_probs = text_probs[:, 0, 1]
                layers = [0, 1, 3, 5]
                # layers = [0, 1, 2, 3]
                anomaly_map_list = []
                tokens = []
                for idx, patch_feature in enumerate(patch_tokens):
                    if idx in layers:
                        patch_feature = patch_feature / patch_feature.norm(dim=-1, keepdim=True)
                        tokens.append(patch_feature)
                        similarity, _ = self.compute_similarity(patch_feature, text_features[0])
                        similarity_map = self.get_similarity_map(similarity[:, 1:, :], self.args.image_size)
                        anomaly_map = (similarity_map[..., 1] + 1 - similarity_map[..., 0]) / 2.0
                        anomaly_map_list.append(anomaly_map)
                return anomaly_map_list, text_probs, tokens, text_features
            else:
                visual_features, _ = self.clip_model.encode_image(image, self.args.features_list)  # 1296 + = 2521
                text_features = text_features.squeeze(dim=0)
                textual_anomaly_map = self.calculate_textual_anomaly_score(visual_features, text_features)
                anomaly_map = textual_anomaly_map
                anomaly_map = F.interpolate(anomaly_map, size=(self.out_size_h, self.out_size_w), mode='bilinear',
                                            align_corners=False)
                am_np = anomaly_map.squeeze(1).cpu().numpy()
                for i in range(am_np.shape[0]):
                    # am_np[i] = gaussian_filter(am_np[i], sigma=4)
                    am_np_list.append(am_np[i])
                am_np_list = np.array(am_np_list)
                class_score = am_np_list.reshape(am_np_list.shape[0], -1).max(axis=1)
                return am_np_list, class_score

    def build_text_feature_gallery(self, text_name):
        normal_phrases = []
        abnormal_phrases = []
        for template_prompt in template_level_prompts:
            # normal prompts
            for normal_prompt in state_level_normal_prompts:
                phrase = template_prompt.format(normal_prompt.format(text_name))
                normal_phrases += [phrase]

            # abnormal prompts
            for abnormal_prompt in state_level_abnormal_prompts:
                phrase = template_prompt.format(abnormal_prompt.format(text_name))
                abnormal_phrases += [phrase]
        normal_phrases = self.tokenizer(normal_phrases).to(self.device)

        abnormal_phrases = self.tokenizer(abnormal_phrases).to(self.device)
        normal_text_features = self.clip_model.encode_text(normal_phrases)
        abnormal_text_features = self.clip_model.encode_text(abnormal_phrases)
        avr_normal_text_features = torch.mean(normal_text_features, dim=0, keepdim=True)
        avr_abnormal_text_features = torch.mean(abnormal_text_features, dim=0, keepdim=True)

        avr_normal_text_features = avr_normal_text_features
        avr_abnormal_text_features = avr_abnormal_text_features
        text_features = torch.cat([avr_normal_text_features,
                                   avr_abnormal_text_features], dim=0)
        text_features /= text_features.norm(dim=-1, keepdim=True)

        return text_features

    def win_img_(self, visual_features):
        visual_gallery = []
        for scale_index in range(len(self.scale_begin_indx)):
            if scale_index == len(self.scale_begin_indx) - 1:
                scale_features = visual_features[self.scale_begin_indx[scale_index]:]
            else:
                scale_features = visual_features[
                                 self.scale_begin_indx[scale_index]:self.scale_begin_indx[scale_index + 1]]
            visual_gallery += [torch.cat(scale_features, dim=0)]
        return visual_gallery

    def calculate_textual_anomaly_score(self, visual_features, text_features):
        N = visual_features[0].shape[0]
        scale_anomaly_scores = []
        token_anomaly_scores = torch.zeros(
            (N, self.clip_model.visual.grid_size[0] * self.clip_model.visual.grid_size[1]))
        token_weights = torch.zeros((N, self.clip_model.visual.grid_size[0] * self.clip_model.visual.grid_size[1]))

        for indx, (features, mask) in enumerate(zip(visual_features, self.clip_model.visual.masks)):
            normality_and_abnormality_score = (100.0 * features @ text_features.T).softmax(dim=-1)
            normality_score = normality_and_abnormality_score[:, 0]
            abnormality_score = normality_and_abnormality_score[:, 1]
            normality_score = normality_score.cpu()

            mask = mask.reshape(-1)
            cur_token_anomaly_score = torch.zeros(
                (N, self.clip_model.visual.grid_size[0] * self.clip_model.visual.grid_size[1]))
            if self.precision == "fp16":
                cur_token_anomaly_score = cur_token_anomaly_score.half()
            cur_token_anomaly_score[:, mask] = (1. / normality_score).unsqueeze(1)
            # cur_token_anomaly_score[:, mask] = (1. - normality_score).unsqueeze(1)
            cur_token_weight = torch.zeros(
                (N, self.clip_model.visual.grid_size[0] * self.clip_model.visual.grid_size[1]))
            cur_token_weight[:, mask] = 1.

            if indx in self.clip_model.visual.scale_begin_indx[1:]:
                # deal with the first two scales
                token_anomaly_scores = token_anomaly_scores / token_weights
                scale_anomaly_scores.append(token_anomaly_scores)

                # another scale, calculate from scratch
                token_anomaly_scores = torch.zeros(
                    (N, self.clip_model.visual.grid_size[0] * self.clip_model.visual.grid_size[1]))
                token_weights = torch.zeros(
                    (N, self.clip_model.visual.grid_size[0] * self.clip_model.visual.grid_size[1]))

            token_weights += cur_token_weight
            token_anomaly_scores += cur_token_anomaly_score

        # deal with the last one
        token_anomaly_scores = token_anomaly_scores / token_weights
        scale_anomaly_scores.append(token_anomaly_scores)

        scale_anomaly_scores = torch.stack(scale_anomaly_scores, dim=0)
        scale_anomaly_scores = torch.mean(scale_anomaly_scores, dim=0)
        scale_anomaly_scores = 1. - 1. / scale_anomaly_scores

        anomaly_map = scale_anomaly_scores.reshape(
            (N, self.clip_model.visual.grid_size[0], self.clip_model.visual.grid_size[1])).unsqueeze(1)
        return anomaly_map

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
