import numpy as np
from torch.utils.data import DataLoader
from loguru import logger

from .dataset import CLIPDataset
from .mvtec import load_mvtec, mvtec_classes
from .visa import load_visa, visa_classes
import torch

mean_train = [0.48145466, 0.4578275, 0.40821073]
std_train = [0.26862954, 0.26130258, 0.27577711]

load_function_dict = {
    'mvtec': load_mvtec,
    'visa': load_visa,

}

dataset_classes = {
    'mvtec': mvtec_classes,
    'visa': visa_classes,
}


def denormalization(x):
    x = (((x.transpose(1, 2, 0) * std_train) + mean_train) * 255.).astype(np.uint8)
    return x


def get_dataloader_from_args(phase, trans=None, target_trans=None, **kwargs):
    dataset_inst = CLIPDataset(
        load_function=load_function_dict[kwargs['train_dataset']],
        category=kwargs['class_name'],
        datasets_path=kwargs['data_path'],
        target_trans=target_trans,
        trans=trans,
        phase=phase,
        k_shot=kwargs['k_shot'],
        experiment_indx=kwargs['experiment_indx']
    )

    if phase == 'train':
        data_loader = DataLoader(dataset_inst, batch_size=kwargs['batch_size'], shuffle=True,
                                 collate_fn=custom_collate_fn,
                                 num_workers=0)
    else:
        data_loader = DataLoader(dataset_inst, batch_size=kwargs['batch_size'], shuffle=False,
                                 collate_fn=custom_collate_fn,
                                 num_workers=0)

    debug_str = f"===> datasets: {kwargs['train_dataset']}, class name/len: {kwargs['class_name']}/{len(dataset_inst)}, batch size: {kwargs['batch_size']}"
    logger.info(debug_str)

    return data_loader, dataset_inst


def custom_collate_fn(batch):
    # 假设 batch 是 [(img, label, path), (img, label, path), ...]
    images = [item[0] for item in batch]  # 提取图像数据
    gt = [item[1] for item in batch]  # 提取标签
    label = [item[2] for item in batch]  # 提取路径（字符串数据）
    img_names = [item[3] for item in batch]
    img_types = [item[4] for item in batch]
    img_path = [item[5] for item in batch]
    gt_path = [item[6] for item in batch]
    gt_a = [item[7] for item in batch]
    # 将图像和标签转换为张量
    images = torch.stack(images)  # 这里假设 images 是 torch 张量
    gt = torch.stack(gt)
    label = torch.tensor(label)
    gt_a = torch.stack(gt_a)
    return images, gt, label, img_names, img_types, img_path, gt_path,gt_a  # 返回图像张量、标签张量和路径列表
