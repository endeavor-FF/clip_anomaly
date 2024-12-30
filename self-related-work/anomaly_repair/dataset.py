import torch.utils.data as data
import json
import random
from PIL import Image
import numpy as np
import torch
import os
from cutpaste import CutPaste
import albumentations as A
import matplotlib.pyplot as plt

cutpaste = CutPaste(transform=False)
import torchvision.transforms as transforms
from utils.transform import image_transform
from torchvision.transforms import Compose, Resize, CenterCrop, ToTensor, Normalize, RandomResizedCrop
from PIL import Image


# def _convert_image_to_rgb(image):
#     return image.convert("RGB")
#
#
# try:
#     from torchvision.transforms import InterpolationMode
#
#     BICUBIC = InterpolationMode.BICUBIC
# except ImportError:
#     BICUBIC = Image.BICUBIC
#
#
# def _transform_test(n_px):
#     return Compose([
#         Resize((n_px, n_px), interpolation=BICUBIC),
#         CenterCrop((n_px, n_px)),
#         _convert_image_to_rgb,
#         ToTensor(),
#         Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
#     ])
#
#
# OPENAI_DATASET_MEAN = (0.48145466, 0.4578275, 0.40821073)
# OPENAI_DATASET_STD = (0.26862954, 0.26130258, 0.27577711)
#
#
# def get_transform(image_size):
#     img_size = image_size
#     preprocess = image_transform(image_size, is_train=False, mean=OPENAI_DATASET_MEAN, std=OPENAI_DATASET_STD)
#     target_transform = transforms.Compose([
#         transforms.Resize((image_size, image_size)),
#         transforms.CenterCrop(image_size),
#         transforms.ToTensor()
#     ])
#     preprocess.transforms[0] = transforms.Resize(size=(image_size, image_size),
#                                                  interpolation=transforms.InterpolationMode.BICUBIC,
#                                                  max_size=None, antialias=None)
#     preprocess.transforms[1] = transforms.CenterCrop(size=(image_size, image_size))
#     return preprocess, target_transform, _transform_test(img_size)


def generate_class_info(dataset_name):
    class_name_map_class_id = {}
    if dataset_name == 'mvtec':
        obj_list = ['carpet', 'bottle', 'hazelnut', 'leather', 'cable', 'capsule', 'grid', 'pill',
                    'transistor', 'metal_nut', 'screw', 'toothbrush', 'zipper', 'tile', 'wood']
    elif dataset_name == 'visa':
        obj_list = ['candle', 'capsules', 'cashew', 'chewinggum', 'fryum', 'macaroni1', 'macaroni2',
                    'pcb1', 'pcb2', 'pcb3', 'pcb4', 'pipe_fryum']
    elif dataset_name == 'mpdd':
        obj_list = ['bracket_black', 'bracket_brown', 'bracket_white', 'connector', 'metal_plate', 'tubes']
    elif dataset_name == 'btad':
        obj_list = ['01', '02', '03']
    elif dataset_name == 'DAGM_KaggleUpload':
        obj_list = ['Class1', 'Class2', 'Class3', 'Class4', 'Class5', 'Class6', 'Class7', 'Class8', 'Class9', 'Class10']
    elif dataset_name == 'SDD':
        obj_list = ['electrical commutators']
    elif dataset_name == 'DTD':
        obj_list = ['Woven_001', 'Woven_127', 'Woven_104', 'Stratified_154', 'Blotchy_099', 'Woven_068', 'Woven_125',
                    'Marbled_078', 'Perforated_037', 'Mesh_114', 'Fibrous_183', 'Matted_069']
    elif dataset_name == 'colon':
        obj_list = ['colon']
    elif dataset_name == 'ISBI':
        obj_list = ['skin']
    elif dataset_name == 'Chest':
        obj_list = ['chest']
    elif dataset_name == 'thyroid':
        obj_list = ['thyroid']
    for k, index in zip(obj_list, range(len(obj_list))):
        class_name_map_class_id[k] = index

    return obj_list, class_name_map_class_id


class Dataset(data.Dataset):
    def __init__(self, root, transform, target_transform, dataset_name, mode='test', train_mode='train'):
        self.root = root
        self.train_mode = train_mode
        self.transform = transform
        self.target_transform = target_transform
        self.data_all = []
        self.mode = mode
        meta_info = json.load(open(f'{self.root}/meta.json', 'r'))
        name = self.root.split('/')[-1]
        meta_info = meta_info[mode]

        self.cls_names = list(meta_info.keys())
        for cls_name in self.cls_names:
            self.data_all.extend(meta_info[cls_name])
        self.length = len(self.data_all)

        self.obj_list, self.class_name_map_class_id = generate_class_info(dataset_name)
        self.img_trans = A.Compose([
            A.Rotate(limit=30, p=0.5),
            A.RandomRotate90(p=0.5),
            A.RandomBrightnessContrast(p=0.5),
            A.GaussNoise(p=0.5),
            A.OneOf([
                A.Blur(blur_limit=3, p=0.5),
                A.ColorJitter(p=0.5),
                A.GaussianBlur(p=0.5),
            ], p=0.5)
        ], is_check_shapes=False)

    def get_cls_names(self):
        return self.obj_list

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        data = self.data_all[index]
        img_path, mask_path, cls_name, specie_name, anomaly = data['img_path'], data['mask_path'], data['cls_name'], \
            data['specie_name'], data['anomaly']
        img = Image.open(os.path.join(self.root, img_path))
        _, aug_img, aug_mask = cutpaste(img)

        if anomaly == 0:
            img_mask = Image.fromarray(np.zeros((img.size[0], img.size[1])), mode='L')
        else:
            if os.path.isdir(os.path.join(self.root, mask_path)):
                # just for classification not report error
                img_mask = Image.fromarray(np.zeros((img.size[0], img.size[1])), mode='L')
            else:
                img_mask = np.array(Image.open(os.path.join(self.root, mask_path)).convert('L')) > 0
                img_mask = Image.fromarray(img_mask.astype(np.uint8) * 255, mode='L')

        if self.train_mode == "train":
            img_mask = np.array(img_mask)
            img = np.array(img)
            augmentations = self.img_trans(mask=img_mask, image=img)
            img = augmentations["image"]
            img_mask = augmentations["mask"]
            img = Image.fromarray(img)
            img_mask = Image.fromarray(img_mask.astype(np.uint8), mode='L')
        # transforms
        aug_img = self.transform(aug_img) if self.transform is not None else img
        img = self.transform(img) if self.transform is not None else img
        img_mask = self.target_transform(
            img_mask) if self.target_transform is not None and img_mask is not None else img_mask
        aug_mask = self.target_transform(
            aug_mask) if self.target_transform is not None and aug_mask is not None else aug_mask
        img_mask = [] if img_mask is None else img_mask
        aug_mask = [] if aug_mask is None else aug_mask
        return {'img': img, 'img_mask': img_mask, 'cls_name': cls_name, 'anomaly': anomaly,
                'img_path': os.path.join(self.root, img_path), "cls_id": self.class_name_map_class_id[cls_name],
                'aug_img': aug_img, 'aug_mask': aug_mask}


if __name__ == '__main__':
    pass
    # args = None
    # _, target_transform, preprocess = get_transform(518)
    # train_data = Dataset(root='/Users/fengfeng/program/paper/mvtecad', transform=preprocess,
    #                      target_transform=target_transform,
    #                      dataset_name='mvtec', train_mode='train')
    # for i, d in enumerate(train_data):
    #     if d['anomaly'] == 0:
    #         continue
    #     key = d.keys()
    #     aug_img = d['aug_img'].permute(1, 2, 0).detach().cpu().numpy()
    #     img = d['img'].permute(1, 2, 0).detach().cpu().numpy()
    #     img_mask = d['img_mask'].permute(1, 2, 0).detach().cpu().numpy()
    #     aug_mask = d['aug_mask'].permute(1, 2, 0).detach().cpu().numpy()
    #     # aug_img = i['aug_img']
    #     # img = i['img']
    #     # img_mask = i['img_mask']
    #     # aug_mask = i['aug_mask']
    #     fig, axs = plt.subplots(2, 2, figsize=(10, 10))
    #     images = [aug_img, aug_mask, img, img_mask]
    #     titles = ["aug_img", "aug_mask", "img", "img_mask"]
    #     for ax, img, title in zip(axs.flatten(), images, titles):
    #         ax.imshow(img)
    #         ax.set_title(title)  # 设置标题
    #         ax.axis('off')  # 不显示坐标轴
    #     plt.tight_layout()
    #     plt.show()
    #     print(i)
