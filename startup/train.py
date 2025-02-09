#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@File   : train.py
@Author : WangFeng
@Date   : 2025/1/15 15:51
@Desc   : 
"""
import argparse

if __name__ == "__main__":
    parser = argparse.ArgumentParser("FiLo Train", add_help=True)
    parser.add_argument(
        "--clip_model", type=str, default="ViT-L-14-336", help="model used"
    )
    parser.add_argument(
        "--clip_pretrained",
        type=str,
        default="openai",
        help="pretrained weight used",
    )
    parser.add_argument(
        "--features_list",
        type=int,
        nargs="+",
        default=[6, 12, 18, 24],
        help="features used",
    )
    parser.add_argument('--scales_switch', nargs='+', type=bool, default=False)
    parser.add_argument('--scales', nargs='+', type=int, default=(2, 3,))

    parser.add_argument(
        "--train_data_path",
        type=str,
        default="./data/visa",
        help="train train_dataset path",
    )
    parser.add_argument("--image_size", type=int, default=518, help="image size")

    parser.add_argument(
        "--train_dataset", type=str, default="visa", help="train train_dataset name"
    )
