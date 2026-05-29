# imports

import torch
import torch.nn as nn
import torch.nn.functional as F
import sys

sys.path.append('codes')
from utils.utils import *
from kernelOp import Kernel_OP

eps = 0.00316

def preprocess_diffuse(diffuse, albedo):
    return diffuse / (albedo + eps)


def postprocess_diffuse(diffuse, albedo):
    return diffuse * (albedo + eps)


def preprocess_specular(specular):
    assert(torch.sum(specular < 0) == 0)
    return torch.log(specular + 1)


def postprocess_specular(specular):
    return torch.exp(specular) - 1


def preprocess_diff_var(variance, albedo):
    return variance / (albedo + eps)**2


def preprocess_spec_var(variance, specular):
    return variance / (specular+1e-5)**2


def gradients(data):
    b, c, h, w = data.shape
    device = data.device
    # h, w, c = data.shape
    # dX = data[:, 1:, :] - data[:, :w - 1, :]
    # dY = data[1:, :, :] - data[:h - 1, :, :]
    dX = data[:,:,:,1:] - data[:,:,:,:w-1]
    dY = data[:,:,1:,:] - data[:,:,:h-1,:]
    # padding with zeros
    # dX = np.concatenate((np.zeros([h,1,c], dtype=np.float32),dX), axis=1)
    # dY = np.concatenate((np.zeros([1,w,c], dtype=np.float32),dY), axis=0)
    dX = torch.cat((
        torch.zeros(b, c, h, 1, dtype=torch.float32, device=device),
        dX), dim=3)
    dY = torch.cat((
        torch.zeros(b, c, 1, w, dtype=torch.float32, device=device),
        dY), dim=2)
    
    # return np.concatenate((dX, dY), axis=2)
    return torch.cat((dX, dY), dim=1)


class KPCN(nn.Module):
    def __init__(self, mode, kernel_size=21) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        assert 'diffuse' == mode or 'specular' == mode
        self.mode = mode
        L = 9 # number of convolutional layers
        hidden_channels = 100
        input_channels = 32

        layers = [
            nn.Conv2d(input_channels, hidden_channels, 5, padding=2),
            nn.ReLU()
        ]
        for l in range(L-2):
            layers += [
                nn.Conv2d(hidden_channels, hidden_channels, 5, padding=2),
                nn.ReLU()
            ]
        layers += [nn.Conv2d(hidden_channels, self.kernel_size**2, 5, padding=2)]
        self.model = nn.Sequential(*layers)
    

    def apply_kernel(self, weights, value):
        _, c, h, w = value.shape
        # weights = F.softmax(weights, dim=1).view(-1, 1, self.kernel_size**2, h, w)
        weights = F.softmax(weights, dim=1)
        # r = self.kernel_size // 2
        # value = F.unfold(value, kernel_size=self.kernel_size, padding=r).view(-1, c, self.kernel_size**2, h, w)
        # return (weights * value).sum(2).view(-1, c, h, w), weights
        return Kernel_OP(self.kernel_size).kernel_filter(value, weights), weights

    
    def forward(self, img, DEBUG=False):
        max_depth = torch.max(img['depth'])
        depth = DepthTransferFunction().forward(img['depth'].clone())
        depth_var = img['depthVariance'] / (max_depth**2 + eps)
        diffuse = preprocess_diffuse(img['diffuse'], img['albedo'])
        specular = preprocess_specular(img['specular'])
        if self.mode == 'diffuse':
            X_input = torch.cat((
                # diffuse
                diffuse,
                preprocess_diff_var(img['diffuseVariance'], img['albedo']),
                gradients(diffuse),
                # normal
                img['normal'],
                img['normalVariance'],
                gradients(img['normal']),
                # depth
                depth,
                depth_var,
                gradients(depth),
                # albedo
                gradients(img['albedo'])
            ), dim=1)
        else:
            X_input = torch.cat((
                # specular
                specular,
                preprocess_spec_var(img['specularVariance'], specular),
                gradients(specular),
                # normal
                img['normal'],
                img['normalVariance'],
                gradients(img['normal']),
                # depth
                depth,
                depth_var,
                gradients(depth),
                # albedo
                gradients(img['albedo'])
            ), dim=1)

        weights = self.model(X_input)
        if self.mode == 'specular':
            ret, weights = self.apply_kernel(weights, specular)
        else:
            ret, weights = self.apply_kernel(weights, img[self.mode])

        if DEBUG:
            return ret, weights.squeeze(1)
        else:
            return ret


class KPCN_total(nn.Module):
    def __init__(self, diffuse: KPCN, specular: KPCN) -> None:
        super().__init__()
        self.diffNet = diffuse
        self.specNet = specular
    
    def forward(self, img):
        x_diff = {
            'diffuse': img['diffuse'].clone(),
            'diffuseVariance': img['diffuseVariance'].clone(),
            'specular': img['specular'].clone(),
            'specularVariance': img['specularVariance'].clone(),
            'normal': img['normal'].clone(),
            'normalVariance': img['normalVariance'].clone(),
            'depth': img['depth'].clone(),
            'depthVariance': img['depthVariance'].clone(),
            'albedo': img['albedo'].clone(),
        }
        x_spec = {
            'diffuse': img['diffuse'].clone(),
            'diffuseVariance': img['diffuseVariance'].clone(),
            'specular': img['specular'].clone(),
            'specularVariance': img['specularVariance'].clone(),
            'normal': img['normal'].clone(),
            'normalVariance': img['normalVariance'].clone(),
            'depth': img['depth'].clone(),
            'depthVariance': img['depthVariance'].clone(),
            'albedo': img['albedo'].clone(),
        }
        diff = self.diffNet(x_diff)
        spec = self.specNet(x_spec)
        return diff + postprocess_specular(spec)