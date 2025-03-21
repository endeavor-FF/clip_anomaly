#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@File   : clip_resnet_repair.py
@Author : WangFeng
@Date   : 2025/3/13 18:54
@Desc   : 
"""
import torch
import matplotlib.pyplot as plt
import seaborn as sns
import torch.nn.functional as F
import startup.ori_clip_model_resnet as CS_CLIP
from torchvision.transforms import Compose, Resize, ToTensor, Normalize
from torchvision.transforms import InterpolationMode
import torch.nn as nn
import torchvision.transforms as transforms
from torchvision.utils import make_grid
import matplotlib.pyplot as plt
import numpy as np

BICUBIC = InterpolationMode.BICUBIC
from PIL import Image


class SEBlock(nn.Module):
    def __init__(self, in_channels, reduction=16):
        super(SEBlock, self).__init__()
        self.global_avg_pool = nn.AdaptiveAvgPool2d(1)  # (B, C, 1, 1)
        self.fc = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(in_channels // reduction, in_channels, bias=False),
            nn.Sigmoid()  # 归一化到 0~1
        )

    def forward(self, x):
        B, C, H, W = x.shape
        y = self.global_avg_pool(x).view(B, C)  # (B, C)
        y = self.fc(y).view(B, C, 1, 1)  # (B, C, 1, 1)
        return x * y, y  # 按通道加权


class HybridRepairLayer(nn.Module):
    def __init__(self, proj_dim):
        super().__init__()
        # Transformer 部分
        self.transformer = nn.TransformerEncoderLayer(proj_dim, nhead=8)
        self.norm1 = nn.LayerNorm(proj_dim)
        self.dropout1 = nn.Dropout(0.1)
        # 卷积部分
        self.conv_block = nn.Sequential(
            nn.Conv1d(proj_dim, proj_dim, kernel_size=3, padding=1),
            nn.GroupNorm(8, proj_dim),
            nn.ReLU(inplace=True)
        )
        self.norm2 = nn.LayerNorm(proj_dim)
        self.dropout2 = nn.Dropout(0.1)

    def forward(self, x):
        # Transformer
        x_trans = self.transformer(x)
        x_trans = self.norm1(x + x_trans)  # 残差连接和归一化
        x_trans = self.dropout1(x_trans)
        # 卷积
        x_conv = self.conv_block(x_trans.permute(0, 2, 1)).permute(0, 2, 1)
        x_conv = self.norm2(x_trans + x_conv)  # 残差连接和归一化
        x_conv = self.dropout2(x_conv)
        return x_conv


class EnhancedCMARNet(nn.Module):
    def __init__(self, num_layers):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(1024, num_heads=8, batch_first=True)
        self.repair_layers = nn.ModuleList([
            HybridRepairLayer(proj_dim=1024)
            for _ in range(num_layers)
        ])
        self.norm1 = nn.LayerNorm(1024)
        self.gate_network = nn.Sequential(
            nn.Linear(1024 * 2, 1024),
            nn.Sigmoid()
        )

    def forward(self, visual_feat, text_feat):
        # visual_feat bs 28 28 d  or bs 7 7 d
        # text_feat 1 2 1024
        visual_seq = visual_feat  # [N, B, D]
        # print(f'visual_seq:{visual_seq.shape}')
        # print(f'text_feat:{text_feat.shape}')
        text_feat = text_feat.expand(visual_seq.shape[0], text_feat.shape[1], text_feat.shape[-1])
        # print(f"text_feat:{text_feat.shape}")
        attn_output, _ = self.cross_attn(
            query=visual_seq,
            key=text_feat,
            value=text_feat
        )
        attn_output = self.norm1(attn_output)
        visual_features = attn_output
        for layer in self.repair_layers:
            # original_feat = visual_features.clone()
            visual_features = layer(visual_features)
            # gate = self.gate_network(torch.cat([original_feat, visual_features], dim=-1))
            # visual_features = gate * visual_features + (1 - gate) * original_feat
        return visual_features


class FusionNet(nn.Module):
    def __init__(self):
        super(FusionNet, self).__init__()
        # 下采样和上采样
        self.downsample_conv = nn.Sequential(
            nn.Conv2d(256, 256, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True)
        )
        self.upsample_conv = nn.Sequential(
            nn.ConvTranspose2d(1024, 1024, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(1024),
            nn.ReLU(inplace=True)
        )
        # 自注意力机制
        # self.self_attention = nn.MultiheadAttention(embed_dim=1792, num_heads=8)
        self.norm = nn.LayerNorm(1792)
        # 通道变换
        self.channel_transform = nn.Sequential(
            nn.Conv2d(1792, 2048, kernel_size=1),
            nn.BatchNorm2d(2048),
            nn.ReLU(inplace=True)
        )
        self.b = SEBlock(1792)

    def forward(self, x):
        '''
        输入: layer1, layer2, layer3 (ResNet的不同尺度特征)
        输出: 融合后的特征 (bs, 2048, h, w)
        '''
        layer1, layer2, layer3 = x
        # 下采样和上采样
        layer1 = self.downsample_conv(layer1)
        layer3 = self.upsample_conv(layer3)
        # 拼接特征
        fusion_feat = torch.cat([layer1, layer2, layer3], dim=1)
        # 归一化
        # fusion_feat = F.layer_norm(fusion_feat, fusion_feat.size()[1:])
        # 自注意力机制
        bs, c, h, w = fusion_feat.shape
        # fusion_feat = fusion_feat.view(bs, c, -1).permute(2, 0, 1)  # (h*w, bs, c)
        # attn_output, attn = self.self_attention(fusion_feat, fusion_feat, fusion_feat)
        attn_output, attn = self.b(fusion_feat)
        # print(
        #     f"Min: {attn.min().item()}, Max: {attn.max().item()}, Mean: {attn.mean().item()}, Std: {attn.std().item()}")
        # plt.figure(figsize=(12, 4))
        # attn_norm = (attn - attn.min()) / (attn.max() - attn.min() + 1e-5)
        # plt.bar(np.arange(len(attn_norm.detach().cpu().numpy())), attn_norm.squeeze().detach().cpu().numpy(), color='b')
        # plt.xlabel("Channel Index")
        # plt.ylabel("Normalized Attention Weight")
        # plt.title("Normalized SEBlock Channel Attention")
        # plt.show()

        # plt.figure(figsize=(12, 2))
        # sns.heatmap(
        #     attn_norm.detach().squeeze().cpu().numpy()[np.newaxis, :],
        #     cmap="viridis",
        #     cbar=True,
        #     xticklabels=False
        # )
        #
        # # 计算每个区间的中点
        # midpoints = [256, 256 + 512, 256 + 512 + 1024]
        # # midpoints = [256 // 2, 256 + 512 // 2, 256 + 512 + 1024 // 2]
        #
        # # 设置横坐标刻度和标签
        # plt.xticks(
        #     ticks=midpoints,
        #     labels=['1', '2', '3'],
        #     fontsize=10
        # )
        #
        # # 设置标题
        # plt.xlabel("Channel Index")
        # plt.title("Channel Attention Distribution")
        #
        # plt.show()
        # # 784 784 attn
        # plt.figure(figsize=(12, 8))
        # sns.heatmap(attn[0, :, :].detach().cpu().numpy(), fmt='.2f', cmap='viridis')
        # plt.title(f'Attention Map')
        # plt.xlabel('Tokens')
        # plt.ylabel('Tokens')
        # plt.show()

        attn_output = attn_output.permute(0, 2, 3, 1).view(bs, h * w, c)
        # print(f'attn_output:{attn_output.shape}')
        # print(f'fusion_feat:{fusion_feat.shape}')
        # 残差连接和归一化
        attn_output = self.norm(attn_output)  # bs 7 19

        # 通道变换
        attn_output = attn_output.permute(0, 2, 1).view(bs, c, h, w)
        output = self.channel_transform(attn_output)
        return output  # (bs, 2048, h, w)


class LearnablePrompt(nn.Module):
    def __init__(self, learnable_length=7):
        super().__init__()
        self.learnable_length = learnable_length
        self.learnable_embeds = nn.Parameter(torch.randn(2, learnable_length, 512))


class CLIP4Repair(nn.Module):
    def __init__(self, device):
        super().__init__()
        self.device = device
        self.model, self.trans = CS_CLIP.load("CS-RN50", device=self.device)
        self.dtype = self.model.dtype
        self.model.eval()
        self.tokenizer = CS_CLIP.tokenize
        # self.text_encoder = LearnableTokenCLIP(text_model=self.model.transformer)
        self.dtype = self.model.dtype
        self.fusion_module = FusionNet()
        self.repair_module = EnhancedCMARNet(2)
        self.prompt_learner = LearnablePrompt()

    def get_text_feats(self):
        # Step 1: 构造输入文本
        texts = ['a normal photo of object', 'a anomaly photo of object']
        extended_texts = [t + " " + "X " * self.prompt_learner.learnable_length for t in texts]
        # extended_texts = extended_texts.to(self.device)
        # Step 2: 分词处理
        batch_encoding = self.tokenizer(extended_texts).to(self.device)
        input_ids = batch_encoding
        # Step 3: 定位x位置
        replace_pos = self._locate_x_positions(input_ids)  # [B, L]

        # Step 4: 嵌入替换
        embeddings = self.model.token_embedding(input_ids)
        batch_indices = torch.arange(input_ids.size(0))[:, None].expand(-1, self.prompt_learner.learnable_length)
        embeddings[batch_indices, replace_pos] = self.prompt_learner.learnable_embeds[:, :, :]
        x = self.model.positional_embedding.type(self.dtype) + embeddings  # bs 77 512
        # tmp = embeddings[batch_indices, replace_pos]

        # Step 5: 编码处理
        x = x.permute(1, 0, 2)  # NLD -> LND
        x = self.model.transformer(x)

        x = x.permute(1, 0, 2)  # NLD -> LND

        x = self.model.ln_final(x).type(self.dtype)

        # x.shape = [batch_size, n_ctx, transformer.width]
        # take features from the eot embedding (eot_token is the highest number in each sequence)
        x = x[torch.arange(x.shape[0]), batch_encoding.argmax(dim=-1)] @ self.model.text_projection
        return x

    def _locate_x_positions(self, input_ids: torch.Tensor) -> torch.Tensor:
        """定位需要替换的x token位置"""
        # x_token_id = self.tokenizer.encode("X", add_special_tokens=False)[0]
        x_token_id = self.tokenizer("X")[0][1]
        x_mask = (input_ids == x_token_id)
        positions = []

        # 逐样本处理
        for i in range(input_ids.size(0)):
            sample_x = torch.where(x_mask[i])[0]
            if len(sample_x) < self.prompt_learner.learnable_length:
                raise ValueError(f"样本{i}中x数量不足（需要{self.prompt_learner.learnable_length}，实际{len(sample_x)}）")
            positions.append(sample_x[-self.prompt_learner.learnable_length:])  # 取末尾的L个x

        return torch.stack(positions)  # [B, L]

    def get_trans(self):
        return self.trans

    def get_attn_pooling(self, x):
        '''
        x [bs,2048,h,w]
        '''
        return self.model.visual.attnpool(x)

    def forward(self, x):
        text_feats = self.get_text_feats()
        text_feats = text_feats.unsqueeze(0)  # 1 2 1024
        x, feats = self.model.encode_image_layer(x)
        ori_layer_1, ori_layer_2, ori_layer_3 = feats[:3]
        # [1, 3137, 1024] 56 * 56 + 1
        # [1, 785, 1024] 28 * 28 + 1
        # [1, 197, 1024] 14 * 14 + 1
        fusion_feat = self.fusion_module((ori_layer_1, ori_layer_2, ori_layer_3))  # bs,2048,28,28

        multimodal_vision_feat = self.get_attn_pooling(fusion_feat)  # bs,28*28+1,1024
        repair_multimodal_vision_feat = self.repair_module(multimodal_vision_feat, text_feats)  #
        cls_repair_vision_feat = self.repair_module(x, text_feats)

        return repair_multimodal_vision_feat, multimodal_vision_feat, cls_repair_vision_feat, x, text_feats


# def forward(self, image, category):
#     with torch.no_grad():
#         image_feat, image_feat_list = self.model.encode_image_layer(image)
#     '''
#     image_feat_list
#     # 0:torch.Size([1, 256, 56, 56]) -> [1, 2048, 56, 56]
#     # 1:torch.Size([1, 512, 28, 28]) -> [1, 2048, 28, 28]
#     # 2:torch.Size([1, 1024, 14, 14]) -> [1, 2048, 14, 14]
#     # 3:torch.Size([1, 2048, 7, 7])
#     # 4:torch.Size([1, 50, 1024])
#     '''
#     ori_layer_1, ori_layer_2, ori_layer_3 = image_feat_list[:3]
#     layer_1, layer_2, layer_3 = self.project_net(ori_layer_1, ori_layer_2, ori_layer_3)
#
#     attn_layer_1 = self.get_attn_pooling(layer_1)  # [1, 3137, 1024] 56 * 56 + 1
#     attn_layer_2 = self.get_attn_pooling(layer_2)  # [1, 785, 1024] 28 * 28 + 1
#     attn_layer_3 = self.get_attn_pooling(layer_3)  # [1, 197, 1024] 14 * 14 + 1
#
#     text_features = self.build_text_feature_gallery(category)  # 2 1024  [2, 1024]

class LearnableTokenCLIP(nn.Module):
    def __init__(self,
                 text_model,
                 num_tokens=11,
                 train_layers=11,
                 insert_position=7):  # 指定插入位置
        super().__init__()

        # 加载原始CLIP模型
        self.text_encoder = text_model
        self.token_dim = self.text_encoder.width

        # 冻结所有参数
        for param in self.text_encoder.parameters():
            param.requires_grad = False

        # 为前N层注入可学习token
        self.num_tokens = num_tokens
        self.train_layers = train_layers
        self.insert_position = insert_position  # 保存插入位置
        self._inject_learnable_tokens()

    def _inject_learnable_tokens(self):
        """分层注入可学习token参数"""
        for layer_idx in range(self.train_layers):
            # 为每层创建独立token
            tokens = nn.Parameter(
                torch.randn(self.num_tokens, self.token_dim) * 0.02
            )
            self.register_parameter(
                f"learn_tokens_{layer_idx}", tokens
            )

            # 修改前向传播方法
            original_layer = self.text_encoder.resblocks[layer_idx]
            self.text_encoder.resblocks[layer_idx] = (
                self._wrap_layer(original_layer, tokens, layer_idx)
            )

    def _wrap_layer(self, original_layer, tokens, idx):
        """创建新的层包装器"""

        class CustomLayer(nn.Module):
            def __init__(self, layer, tokens, insert_position, idx):
                super().__init__()
                self.layer = layer
                self.tokens = tokens
                self.idx = idx
                self.insert_position = insert_position
                self.token_norm = nn.LayerNorm(self.layer.ln_1.normalized_shape[0])

            def forward(self, hidden_states, *args, **kwargs):
                # 获取可学习token并归一化
                learned_tokens = self.token_norm(self.tokens).unsqueeze(0).expand(hidden_states.size(0), -1, -1)

                # 在指定位置插入可学习token
                extended_states = torch.cat([
                    hidden_states[:, :self.insert_position, :],  # 插入位置前的部分
                    learned_tokens,  # 可学习token
                    hidden_states[:, self.insert_position + self.tokens.shape[0]:, :]  # 插入位置后的部分
                ], dim=1)

                # 执行原始层计算
                extended_states = extended_states.permute(1, 0, 2)
                outputs = self.layer(extended_states, *args, **kwargs)
                extended_states = outputs
                if self.idx != 10:
                    extended_states = extended_states.permute(1, 0, 2)

                return extended_states

        return CustomLayer(original_layer, tokens, self.insert_position, idx)

    def get_trainable_params(self):
        """获取可训练参数"""
        return [p for n, p in self.named_parameters() if "learn_tokens_" in n]

    def get_trainable_dict(self):
        return {name: param for name, param in self.named_parameters() if "learn_tokens_" in name}

    def forward(self, input_ids, **kwargs):
        return self.text_encoder(input_ids, **kwargs)


# 加载并预处理图像
def preprocess_image(image_path):
    image = Image.open(image_path).convert('RGB')
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    return transform(image).unsqueeze(0)


class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None

        # 注册钩子以获取梯度和激活值
        target_layer.register_forward_hook(self.save_activations)
        target_layer.register_backward_hook(self.save_gradients)

    def save_activations(self, module, input, output):
        self.activations = output

    def save_gradients(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def forward(self, x):
        return self.model(x)

    def backward(self, output):
        output.backward(torch.ones_like(output), retain_graph=True)

    def generate_cam(self, x):
        # 前向传播
        output = self.forward(x)

        # 反向传播
        self.backward(output)

        # 计算权重
        if len(self.gradients.shape) == 3:
            self.gradients = self.gradients[:, 1:, :].permute(0, 2, 1)
            self.gradients = self.gradients.reshape(1, -1, 7, 7)
            self.activations = self.activations[:, 1:, :].permute(0, 2, 1)
            self.activations = self.activations.reshape(1, -1, 7, 7)

        weights = torch.mean(self.gradients, dim=(2, 3), keepdim=True)

        # 生成 CAM
        cam = torch.sum(self.activations * weights, dim=1, keepdim=True)
        cam = torch.relu(cam)  # ReLU 激活
        cam = torch.nn.functional.interpolate(cam, size=x.shape[2:], mode='bilinear', align_corners=False)
        cam = cam - cam.min()
        cam = cam / cam.max()
        return cam.detach()


def visualize_gradcam(image_path, model, target_layers):
    image = preprocess_image(image_path)
    image.requires_grad_()
    image_ori = Image.open(image_path)
    target_trans = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor()
    ])
    image_ori = target_trans(image_ori)

    # 存储所有层的 CAM
    cams = []
    for layer in target_layers:
        grad_cam = GradCAM(model, layer)
        cam = grad_cam.generate_cam(image)
        cams.append(cam)

    # 可视化
    fig, axes = plt.subplots(1, len(target_layers) + 1, figsize=(20, 5))
    axes[0].imshow(np.transpose(image_ori.squeeze().detach().numpy(), (1, 2, 0)))
    axes[0].set_title("Original Image")
    axes[0].axis('off')

    for i, cam in enumerate(cams):
        axes[i + 1].imshow(cam.squeeze().numpy(), cmap='jet')
        axes[i + 1].set_title(f"Resnet Layer {i + 1}")
        if i == len(cams) - 1:
            axes[i + 1].set_title(f"Multimodal Space Feature")

        axes[i + 1].axis('off')

    plt.show()


if __name__ == '__main__':
    pass
    # path = '/Users/fengfeng/Desktop/MPDD/bracket_black/train/good/005.png'
    # # category = 'hazelnut'
    # model = CLIP4Repair('cpu')
    # model.get_text_feats()
    # x = model(torch.randn(1, 3, 224, 224))
    # net = nn.MultiheadAttention(1024, num_heads=8, batch_first=True)
    #
    # attn_output, _ = net(
    #     query=torch.randn(14, 785, 1024),
    #     key=torch.randn(14, 2, 1024),
    #     value=torch.randn(14, 2, 1024)
    # )
    # attn_output
    # pass
    # model, _ = CS_CLIP.load("CS-RN50", device='cpu')
    #
    # target_layers = [
    #     model.visual.layer1[-1].conv3,
    #     model.visual.layer2[-1].conv3,
    #     model.visual.layer3[-1].conv3,
    #     model.visual.layer4[-1].conv3,
    #     model.visual.attnpool,
    # ]
    # #

    # visualize_gradcam(path, model.visual, target_layers)
