import torch
import torch.utils.data

import numpy as np
from glob import glob
import re
import random

from utils.utils import *

# BUFFER = dict()
# delay = 1e-2

class Dataset(torch.utils.data.Dataset):
    def __init__(
        self, path,
        batch_size,
        gt_tag='default',
        need_half=False
        ) -> None:
        super().__init__()

        self.path = path
        self.batch_size = batch_size
        self.patches_per_image = 256
        self.patch_size = 128
        self.gt_tag = gt_tag
        self.image_files_pair = list(tuple())
        self.need_half = need_half
        # self.samples = list()
        SCENE = [
            'bathroom',
            'bedroom',
            'classroom',
            'car2',
            'staircase',
            'spaceship',
            'dining-room',
        ]

        for folder in SCENE:
            path = join_path('/data/qpj/MC_Kernel_regression/data/', folder)
            # scene_list = get_scene_name_list(self.path, suffix='exr.npy')
            scene_list = get_scene_name_list(path, suffix='exr.npy')

            for i, scene in enumerate(scene_list):
                # if i > 50:
                if i > 20:
                # if i > 10:
                    break
                exr_list = sorted(list(glob(f'{scene}-*.exr.npy')), key=get_spp)
                if self.gt_tag not in exr_list[-1]:
                    exr_list.pop()
                ref_img = exr_list[-1]
                for in_img in exr_list[:-1]:
                    if get_spp(in_img) in [32, 128]:
                    # if get_spp(in_img) in [32, 64, 128, 512, 2048]:
                        self.image_files_pair.append((in_img, ref_img))
        
        # self.image_files_pair = self.image_files_pair[-800:]

        # print(f'datasets patches num: {self.__len__()}')
    

    def shuffle(self):
        # random.seed('Pengju Qiao @ UCAS')
        random.shuffle(self.image_files_pair)


    def __len__(self):
        return len(self.image_files_pair) * self.patches_per_image
    
    
    def __getitem__(self, index):
        img_idx = index // self.patches_per_image
        pat_idx = index % self.patches_per_image
        if (pat_idx == 0):
            self.samples = []
            # load image
            if self.need_half:
                in_fn, half_fn, gt_fn = self.image_files_pair[img_idx]
                half_data = np.load(half_fn, allow_pickle=True).item()
            else:
                in_fn, gt_fn = self.image_files_pair[img_idx]
            in_data = np.load(in_fn, allow_pickle=True).item()
            in_data['spp'] = np.ones_like(in_data['colorVariance'], dtype=np.float32) * np.float32(get_spp(in_fn))
            if self.need_half:
                for k, v in half_data.items():
                    in_data[k+'_half'] = v
            # gt_data = np.load(gt_fn, allow_pickle=True).item()['default']
            gt_data = np.load(gt_fn, allow_pickle=True).item()[self.gt_tag]
            patches = sample_patches_strided(gt_data.shape[:-1], self.patch_size, self.patches_per_image)
            assert len(patches) == self.patches_per_image
            for pos in patches:
                self.samples.append((crop(in_data, pos, self.patch_size), crop(gt_data, pos, self.patch_size)))
        
        in_image, gt_image = self.samples[pat_idx]
        # return self.in_image[pat_idx], self.gt_image[pat_idx] 
        return dict_to_tensor(in_image), image_to_tensor(gt_image)