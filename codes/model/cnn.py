import torch
import torch.nn as nn
import torch.nn.functional as F

import sys
sys.path.append('..')
sys.path.append('.')

from utils.utils import *
from kernelOp import Kernel_OP

class KPCN(nn.Module):
    def __init__(self, in_channels, kernel_size=11) -> None:
        super().__init__()
        self.kernel_size = kernel_size

        self.model = nn.Sequential(
            nn.Conv2d(in_channels, 100, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(100, 100, 5, padding=2),
            nn.ReLU(),
            nn.Conv2d(100, 100, 5, padding=2),
            nn.ReLU(),
            nn.Conv2d(100, 100, 5, padding=2),
            nn.ReLU(),
            nn.Conv2d(100, 100, 5, padding=2),
            nn.ReLU(),
            nn.Conv2d(100, 100, 5, padding=2),
            nn.ReLU(),
            nn.Conv2d(100, 100, 5, padding=2),
            nn.ReLU(),
            nn.Conv2d(100, 100, 5, padding=2),
            nn.ReLU(),
            nn.Conv2d(100, self.kernel_size**2, 3, padding=1),
        )
        self.channels = [
            'default',
            'colorVariance',
            'albedo',
            'albedoVariance',
            # 'depth',
            # 'depthVariance',
            'diffuse',
            'diffuseVariance',
            'normal',
            'normalVariance',
            'specular',
            'specularVariance',
            # 'visibility',
            # 'visibilityVariance',
        ]
    

    def forward(self, img):
        radiance = img['default']
        X_input = torch.cat(tuple([forward_trans(img[c], type=c) for c in self.channels]), dim=1)

        kernel = self.model(X_input)

        kernel = torch.pow(kernel, 2)
        ret = Kernel_OP.kernel_filter(radiance, kernel)

        # # kernel = kernel / (torch.sum(kernel, dim=1, keepdim=True) + 1e-8)
        # # kernel = kernel.unsqueeze(1)
        # kernel = F.softmax(kernel, dim=1).unsqueeze(1)
        # radiance_slice = F.unfold(radiance, self.kernel_size, padding=self.kernel_size//2)
        # radiance_slice = radiance_slice.view(-1, 3, self.kernel_size**2, radiance.shape[2], radiance.shape[3])
        # ret = torch.sum(kernel*radiance_slice, dim=2)

        return ret