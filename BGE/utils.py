import torch
import torch.nn.functional as F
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
    a_map_en = F.interpolate(en_f_map, size=518, mode='bilinear')  # b 2 518 518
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
    similarity = F.interpolate(similarity.unsqueeze(1), size=518, mode='bilinear')  # [b, 1, 518, 518]
    
    return similarity.squeeze(1)  # [b, 518, 518]
