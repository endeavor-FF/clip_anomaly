import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from math import exp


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


class BinaryDiceLoss(nn.Module):
    def __init__(self):
        super(BinaryDiceLoss, self).__init__()

    def forward(self, input, targets):
        # 获取每个批次的大小 N
        N = targets.size()[0]
        # 平滑变量
        smooth = 1
        # 将宽高 reshape 到同一纬度
        input_flat = input.view(N, -1)
        targets_flat = targets.view(N, -1)

        # 计算交集
        intersection = input_flat * targets_flat
        N_dice_eff = (2 * intersection.sum(1) + smooth) / (input_flat.sum(1) + targets_flat.sum(1) + smooth)
        # 计算一个批次中平均每张图的损失
        loss = 1 - N_dice_eff.sum() / N
        return loss


def loss_function(pre_f, post_f, target):
    '''

    Parameters
    ----------
    pre_f (dim,w,h)
    post_f(dim,w,h)
    target 0 / 1

    Returns
    -------

    '''
    cos_loss = torch.nn.CosineSimilarity()
    # 异常 并修复  两者的相似度为0
    if bool(target == 1):
        loss = torch.mean(1 + cos_loss(pre_f.view(1, -1), post_f.view(1, -1)))
    else:
        # 正常  两者的相似度为1
        loss = torch.mean(1 - cos_loss(pre_f.view(1, -1), post_f.view(1, -1)))
    return loss


def loss_function_2(pre_f, post_f):
    '''

    Parameters
    ----------
    pre_f (batch_size,N,dim)
    post_f(batch_size,N,dim)

    Returns
    -------
    b =

    '''
    cos_loss = torch.nn.CosineSimilarity()
    # 异常 并修复  两者的相似度为0
    # print(f'pre_f:{pre_f.shape}')
    loss = torch.mean(1 - cos_loss(pre_f.view(1, -1), post_f.view(1, -1)))
    return loss


def loss_function_3(pre_f, post_f):
    '''
    计算跨模态特征的余弦相似度对齐损失

    Parameters
    ----------
    pre_f : torch.Tensor (batch_size, N, dim)
        前置模态特征（如文本特征）
    post_f : torch.Tensor (batch_size, N, dim)
        后置模态特征（如图像特征）

    Returns
    -------
    loss : torch.Tensor
        余弦对齐损失（标量值）
    '''
    # 计算逐patch的余弦相似度
    # [batch_size, N]
    cos_sim = F.cosine_similarity(pre_f, post_f, dim=2)

    # 对每个样本的所有patch取平均相似度
    # [batch_size]
    avg_sim = torch.mean(cos_sim, dim=1)

    # 计算对齐损失（最大化相似度等价于最小化1-sim）
    # 最终取batch平均
    loss = 1 - torch.mean(avg_sim)

    return loss


class TripletLoss(nn.Module):
    def __init__(self, alpha=0.2):
        super().__init__()
        self.alpha = alpha

    def forward(self, img, normal, abnormal):
        # img （b,1370,1,768）
        # norm (b,1370,1,768)
        b = img.shape[0]
        d_normal = 1 - torch.cosine_similarity(img.reshape(b, -1), normal.reshape(b, -1))  # b
        d_abnormal = 1 - torch.cosine_similarity(img.reshape(b, -1), abnormal.reshape(b, -1))
        loss = torch.relu(d_normal - d_abnormal + self.alpha)
        return loss.mean()


class PairedInfoNCELoss(nn.Module):
    def __init__(self, temperature=0.07):
        super().__init__()
        self.temperature = temperature
        self.cos = nn.CosineSimilarity(dim=-1)  # 专用余弦相似度计算层

    def forward(self, pos_vec, neg_vec, pos_text, neg_text):
        """
        输入说明:
        pos_vec:   (B, D) 正样本特征向量
        neg_vec:   (B, D) 负样本特征向量
        pos_text:  (B, D) 对应的正描述文本特征
        neg_text:  (B, D) 对应的负描述文本特征
        """
        # 特征归一化
        pos_vec = F.normalize(pos_vec, dim=-1)
        pos_text = F.normalize(pos_text, dim=-1)
        neg_text = F.normalize(neg_text, dim=-1)

        # 计算正样本对相似度
        pos_sim = self.cos(pos_vec, pos_text)  # (B,)

        # 计算负样本对相似度（逐样本配对）
        neg_sim = self.cos(pos_vec, neg_text)  # (B,)

        # 构造对比logits
        logits = torch.stack([pos_sim, neg_sim], dim=1)  # (B, 2)
        logits /= self.temperature

        # 标签全为0（表示正样本对在第一个位置）
        labels = torch.zeros(logits.size(0), dtype=torch.long, device=logits.device)

        return F.cross_entropy(logits, labels)


class DualContrastiveLoss(nn.Module):
    def __init__(self, temperature=0.07, alpha=1):
        super().__init__()
        self.temperature = temperature  # 温度系数控制相似度分布
        self.alpha = alpha  # 负对惩罚项的权重系数
        self.cos = nn.CosineSimilarity(dim=-1)  # 余弦相似度计算器

    def forward(self, pos_vec, neg_vec, pos_text, neg_text):
        """
        改进版显式正负对比损失

        参数说明：
        pos_vec:   (B, D) 正样本图像特征
        neg_vec:   (B, D) 负样本图像特征（增强生成）
        pos_text:  (B, D) 正文本特征
        neg_text:  (B, D) 负文本特征
        """
        # 特征归一化处理
        pos_vec = F.normalize(pos_vec, p=2, dim=-1)
        neg_vec = F.normalize(neg_vec, p=2, dim=-1)
        pos_text = F.normalize(pos_text, p=2, dim=-1)
        neg_text = F.normalize(neg_text, p=2, dim=-1)

        # 计算正对相似度
        pos_img2txt = self.cos(pos_vec, pos_text) / self.temperature  # (B,)
        pos_neg2neg = self.cos(neg_vec, neg_text) / self.temperature  # (B,)

        # 计算跨对相似度（需要惩罚的负对）
        neg_img2txt = self.cos(pos_vec, neg_text) / self.temperature  # (B,)
        neg_txt2img = self.cos(neg_vec, pos_text) / self.temperature  # (B,)

        # 构造对比目标
        batch_size = pos_vec.size(0)
        device = pos_vec.device

        # 主对比损失：正对相似度最大化
        logits_positive = torch.cat([pos_img2txt.unsqueeze(1),
                                     pos_neg2neg.unsqueeze(1)], dim=1)  # (B, 2)
        targets_positive = torch.ones(batch_size, dtype=torch.long, device=device)
        loss_positive = F.cross_entropy(logits_positive, targets_positive)

        # 负对惩罚损失：跨对相似度最小化
        logits_negative = torch.cat([neg_img2txt.unsqueeze(1),
                                     neg_txt2img.unsqueeze(1)], dim=1)  # (B, 2)
        targets_negative = torch.zeros(batch_size, dtype=torch.long, device=device)
        loss_negative = F.cross_entropy(logits_negative, targets_negative)

        # 总损失组合
        total_loss = loss_positive + self.alpha * loss_negative

        return total_loss


class EnhancedDualLoss(DualContrastiveLoss):
    def forward(self, pos_vec, neg_vec, pos_text, neg_text):
        # 原有损失计算
        original_loss = super().forward(pos_vec, neg_vec, pos_text, neg_text)

        # 新增文本间对比损失
        text_sim = self.cos(pos_text, neg_text)  # (B,)
        text_loss = torch.relu(text_sim - 0.4).mean()  # 强制文本间相似度<0.5

        return original_loss + 0.3 * text_loss  # 调节权重


class HybridLoss(nn.Module):
    def __init__(self, alpha=0.85, gamma=3.0, smooth=1e-6):
        """
        混合损失函数：Focal BCE + Dice Loss
        参数：
            alpha (float): BCE损失权重 (默认0.5)
            gamma (float): Focal Loss调节因子 (默认2.0)
            smooth (float): 数值稳定性常数 (默认1e-6)
        """
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.smooth = smooth

        # 自动处理logits的BCE损失
        self.bce = nn.BCELoss(reduction='none')

    def focal_bce(self, pred, target):
        """
        Focal BCE损失实现
        输入形状：
            pred:   (N, H, W) 未经sigmoid的logits
            target: (N, H, W) 二值化掩膜
        """
        # 计算基础BCE损失
        bce = self.bce(pred, target)

        # 计算概率并生成权重矩阵
        p = pred.clone()
        p_t = p * target + (1 - p) * (1 - target)  # 正确分类的概率
        alpha_t = torch.ones_like(p) * 0.9 * target + torch.ones_like(p) * 0.1 * (1 - target)

        # Focal权重计算
        modulating_factor = (1.0 - p_t) ** self.gamma

        # 组合最终损失
        focal_loss = alpha_t * modulating_factor * bce

        # 批次平均
        return focal_loss.mean()

    def dice_loss(self, pred, target):
        """
        Dice Loss实现（带logits支持）
        输入形状：
            pred:   (N, H, W) 未经sigmoid的logits
            target: (N, H, W) 二值化掩膜
        """
        # 自动sigmoid处理

        # 展平维度
        pred_flat = pred.reshape(pred.size(0), -1)  # (N, H*W)
        target_flat = target.reshape(target.size(0), -1).float()  # (N, H*W)

        # 计算交集和并集
        intersection = (pred_flat * target_flat).sum(dim=1)  # (N,)
        union = pred_flat.sum(dim=1) + target_flat.sum(dim=1)  # (N,)

        # Dice系数计算
        dice = (2. * intersection + self.smooth) / (union + self.smooth)

        # 返回平均损失
        return 1 - dice.mean()

    def forward(self, pred, target):
        """
        前向计算
        输入形状验证：
            pred:   (N, H, W) 模型输出logits
            target: (N, H, W) 真实掩膜 (值域0-1)
        """
        # 形状验证
        if pred.shape != target.shape:
            pred = pred.squeeze()
            target = target.squeeze()
        assert pred.shape == target.shape, f"形状不匹配: pred {pred.shape}, target {target.shape}"

        # 计算各分量损失
        focal_loss = self.focal_bce(pred, target)
        dice = self.dice_loss(pred, target)

        # 加权混合
        total_loss = self.alpha * focal_loss + (1 - self.alpha) * dice

        return total_loss
