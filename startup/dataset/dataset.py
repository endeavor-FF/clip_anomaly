import os

import cv2
import numpy as np
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms as transforms


class CLIPDataset(Dataset):
    def __init__(self, load_function, datasets_path, category, phase, k_shot, trans=None, target_trans=None,
                 experiment_indx=0):

        self.load_function = load_function
        self.phase = phase
        self.transform = trans
        self.target_transform = target_trans
        assert k_shot in [0, 1, 5, 10]
        assert experiment_indx in [0, 1, 2]

        self.category = category

        # load dataset
        self.img_paths, self.gt_paths, self.labels, self.types = self.load_dataset(k_shot,
                                                                                   experiment_indx,
                                                                                   datasets_path)  # self.labels => good : 0, anomaly : 1

    def load_dataset(self, k_shot, experiment_indx, data_path):

        (train_img_tot_paths, train_gt_tot_paths, train_tot_labels, train_tot_types), \
            (test_img_tot_paths, test_gt_tot_paths, test_tot_labels, test_tot_types) = self.load_function(self.category,
                                                                                                          k_shot,
                                                                                                          data_path,
                                                                                                          experiment_indx)

        if self.phase == 'train':

            return train_img_tot_paths, \
                train_gt_tot_paths, \
                train_tot_labels, \
                train_tot_types
        else:
            return test_img_tot_paths, test_gt_tot_paths, test_tot_labels, test_tot_types

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        img_path, gt_path, label, img_type = self.img_paths[idx], self.gt_paths[idx], self.labels[idx], self.types[idx]
        # img = cv2.imread(img_path, cv2.IMREAD_COLOR)
        img = Image.open(img_path)
        if label == 0:
            # gt = np.zeros([img.shape[0], img.shape[0]])
            gt = Image.fromarray(np.zeros((img.size[0], img.size[1])), mode='L')
            gt_a = Image.fromarray(np.zeros((37, 37)), mode='L')
        else:
            # gt = cv2.imread(gt, cv2.IMREAD_GRAYSCALE)
            gt = np.array(Image.open(gt_path).convert('L')) > 0
            gt = Image.fromarray(gt.astype(np.uint8) * 255, mode='L')
            gt_a = Image.fromarray(gt.astype(np.uint8) * 255, mode='L')

            # gt[gt > 0] = 255

        # img = cv2.resize(img, (1024, 1024))
        # gt = cv2.resize(gt, (1024, 1024), interpolation=cv2.INTER_NEAREST)

        img_name = f'{self.category}-{img_type}-{os.path.basename(img_path[:-4])}'
        img = self.transform(img) if self.transform else None
        gt = self.target_transform(gt) if self.transform else None
        trans_gt = self.custom_target_trans()
        gt_a = trans_gt(gt_a)
        # print(f'gt_a{gt_a.shape}')
        return img, gt, label, img_name, img_type, img_path, gt_path, gt_a

    def custom_target_trans(self):

        return transforms.Compose([
            transforms.Resize((37, 37)),
            transforms.CenterCrop(37),
            transforms.ToTensor()
        ])
