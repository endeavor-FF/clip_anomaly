import torch
import torch.nn.functional as F
import numpy as np
from skimage import measure
from sklearn.metrics import auc, roc_auc_score, average_precision_score
def get_scores(en_f, text_feature):
    '''
    en_f : b 1369 1024
    text_feature : b 1 2 1024
    '''
    side = int(en_f.shape[1] ** 0.5)
    b = en_f.shape[0]
    en_f_map = text_feature * en_f.unsqueeze(dim=2)  # b 1 2 768 * b 1369 1 768
    en_f_map = en_f_map.sum(-1)  # b 1369 2 768
    # en_f_map = en_f_map.softmax(dim=-1)
    en_f_map = en_f_map.permute(0, 2, 1).reshape(b, -1, side, side)
    a_map_en = F.interpolate(en_f_map, size=224, mode='bilinear')  # b 2 518 518
    a_map_en = torch.softmax(a_map_en, dim=1)
    a_map_en = a_map_en[:, 1, :, :]  # b 518 518
    return a_map_en
def get_vision_scores(normal_vision, inference_vision):
    '''计算参考图像和推理图像之间的patch相似度
    
    Args:
        normal_vision: 参考图像特征 [b, n_patches, dim]
        inference_vision: 推理图像特征 [b, n_patches, dim]
        
    Returns:
        torch.Tensor: 异常检测的相似度图 [b, h, w]
    '''
    side = int(inference_vision.shape[1] ** 0.5)
    b = inference_vision.shape[0]
    
    # 计算patch之间的相似度
    normal_vision = normal_vision[:, 1:, :]  # 移除CLS token
    inference_vision = inference_vision[:, 1:, :]  # 移除CLS token
    
    # 计算余弦相似度
    normal_vision = F.normalize(normal_vision, dim=-1)
    inference_vision = F.normalize(inference_vision, dim=-1)
    
    similarity = torch.bmm(inference_vision, normal_vision.transpose(1, 2))  # [b, n_patches, n_patches]
    
    # 取每个patch的最大相似度
    similarity = similarity.max(dim=2)[0]  # [b, n_patches]
    
    # 重塑为图像形状并上采样
    similarity = similarity.reshape(b, side, side)
    similarity = F.interpolate(similarity.unsqueeze(1), size=224, mode='bilinear')  # [b, 1, 518, 518]
    
    return similarity.squeeze(1)  # [b, 518, 518]
def cal_pro_score(masks, amaps, max_step=200, expect_fpr=0.3):
    # ref: https://github.com/gudovskiy/cflow-ad/blob/master/train.py
    binary_amaps = np.zeros_like(amaps, dtype=bool)
    min_th, max_th = amaps.min(), amaps.max()
    delta = (max_th - min_th) / max_step
    pros, fprs, ths = [], [], []
    for th in np.arange(min_th, max_th, delta):
        binary_amaps[amaps <= th], binary_amaps[amaps > th] = 0, 1
        pro = []
        for binary_amap, mask in zip(binary_amaps, masks):
            for region in measure.regionprops(measure.label(mask)):
                tp_pixels = binary_amap[region.coords[:, 0], region.coords[:, 1]].sum()
                pro.append(tp_pixels / region.area)
        inverse_masks = 1 - masks
        fp_pixels = np.logical_and(inverse_masks, binary_amaps).sum()
        fpr = fp_pixels / inverse_masks.sum()
        pros.append(np.array(pro).mean())
        fprs.append(fpr)
        ths.append(th)
    pros, fprs, ths = np.array(pros), np.array(fprs), np.array(ths)
    idxes = fprs < expect_fpr
    fprs = fprs[idxes]
    fprs = (fprs - fprs.min()) / (fprs.max() - fprs.min())
    pro_auc = auc(fprs, pros[idxes])
    return pro_auc