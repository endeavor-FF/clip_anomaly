#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@File   : __init__.py
@Author : WangFeng
@Date   : 2025/1/15 15:34
@Desc   : 
"""

from startup.ad_clip.vanilla import Vanilla
from startup.ad_clip.clip_vision import CLIPVision
from startup.ad_clip.clip_vision_repair import CLIPVisionWithRepair
from startup.ad_clip.clip_distillation import CLIPDistill4AD, Decoder
from startup.ad_clip.clip_norm_distillation import MRKD4AD
from startup.ad_clip.clip_resnet_repair import CLIP4Repair
from startup.ad_clip.clip_bimodal_few_shot import BiModalCLIP
from startup.ad_clip.clip_single_modal_distillation import CLIPDistillBaseline
