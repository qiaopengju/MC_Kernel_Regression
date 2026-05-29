import torch
import torch.utils.data

import numpy as np
from glob import glob
from tqdm import tqdm

from utils.utils import *

class Dataset(torch.utils.data.Dataset):
    def __init__(self) -> None:
        super().__init__()
        self.patches_per_image = 256
        self.patch_size = 128
        train_files = glob("/nas/qpj/project/NeuralJS_combiner/data/train/input/npy/*.npy")
        self.samples = list()
        
        for fn in tqdm(train_files):
            img = np.load(fn)
            patches = sample_patches_strided(img.shape[:-1], self.patch_size, self.patches_per_image)
            assert(len(patches) == self.patches_per_image)
            for pos in patches:
                self.samples.append(crop(img, pos, self.patch_size))
    

    def __len__(self):
        return len(self.samples)
    
    
    def __getitem__(self, index):
        image = torch.from_numpy(self.samples[index]).permute([2, 0, 1])
        image = torch.nan_to_num(image)
        return image[:10,:,:], image[10:,:,:]