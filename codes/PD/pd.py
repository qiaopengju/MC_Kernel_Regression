import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F
import random
import sys
sys.path.append('codes')

from utils.utils import *

# 3x3 convolution module
def Conv(in_channels, out_channels, kernel_size=3, padding=1):
    return nn.Conv2d(in_channels, out_channels, kernel_size, padding=padding)

def relu(x):
    return F.relu(x, inplace=True)

class AtanTransferFunction():
    def forward(self, y):
        return torch.atan(y)

    def inverse(self, x):
        return torch.tan(x)

feature = [
    'diffuse',
    'diffuseVariance',
    'specular',
    'specularVariance',
    'albedo',
    'albedoVariance',
    'normal',
    'normalVariance',
    'depth',
    'depthVariance',
    'albedo'
]


def compute_sure(denoiser, input, device):
    sure_mc_iterations=1 #4
    eps = 1e-4
    variance = input['colorVariance'].copy()
    hdr = input['default'].copy()
    sure = np.zeros_like(hdr)
    with torch.no_grad():
        F_x = tensor_to_image(denoiser(dict_to_tensor(input, batch=True,device=device)))
    for _ in range(sure_mc_iterations):
        x_plus_eps_b = {fea: input[fea].copy() for fea in feature}
        b = np.random.normal(np.zeros_like(hdr), np.sqrt(variance))
        for fea in feature:
            if 'Variance' in fea or 'depth' in fea:
                x_plus_eps_b[fea] += np.expand_dims((eps * b).mean(2), 2)
            else:
                x_plus_eps_b[fea] += eps * b
            if fea != 'depth' and fea != 'normal':
                x_plus_eps_b[fea] = np.clip(x_plus_eps_b[fea], 0.0, np.max(x_plus_eps_b[fea]))
        F_x_plus_eps_b = tensor_to_image(denoiser(dict_to_tensor(x_plus_eps_b, batch=True, device=device)))

        sure += b * (F_x_plus_eps_b - F_x)
    sure *= 2. / (eps * float(sure_mc_iterations))
    sure += np.square(F_x - hdr) - variance

    return sure


class PDNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_i = Conv(10 + 6, 48, 5, 2)
        self.res_1_conv_1 = Conv(48, 48, 3, 1)
        self.res_1_conv_2 = Conv(48, 48, 3, 1)
        self.res_2_conv_1 = Conv(48, 48, 3, 1)
        self.res_2_conv_2 = Conv(48, 48, 3, 1)
        self.conv_o = Conv(48, 9, 3, 1)
    
    

    def t_test(self, alpha, hdr, den, var, params=(2.0, 4.2)):
        blur_size = 11
        blur_sigma = 100
        blur_sigma *= torch.sqrt(torch.clamp(torch.mean(var), 0, 1))
        blur_sigma = torch.clamp(blur_sigma, 1e-3)

        device = hdr.device

        pad = (int((blur_size - 1) / 2), int((blur_size - 1) / 2))
        weights = torch.zeros((1, 3, blur_size, blur_size), device=device)
        for i in range(blur_size):
            x = float(i - (blur_size - 1) / 2)
            for j in range(blur_size):
                y = float(j - (blur_size - 1) / 2)
                weights[0, 0, i, j] = torch.exp(-0.5 * (x ** 2 + y ** 2) / (blur_sigma ** 2))
                weights[0, 1, i, j] = torch.exp(-0.5 * (x ** 2 + y ** 2) / (blur_sigma ** 2))
                weights[0, 2, i, j] = torch.exp(-0.5 * (x ** 2 + y ** 2) / (blur_sigma ** 2))
        weights /= blur_sigma * np.sqrt(2 * np.pi)

        hdr_blur = torch.conv2d(hdr, weights, padding=pad)
        den_blur = torch.conv2d(hdr + alpha * (den - hdr), weights, padding=pad)
        var_blur = torch.conv2d(var, torch.square(weights.mean(1).unsqueeze(1)), padding=pad)

        maxpool2d = torch.nn.MaxPool2d(blur_size, stride=1, padding=pad, dilation=1, return_indices=True)
        var_max, indices = maxpool2d(var)
        var_blur = var_blur + torch.sum(var_max, dim=1, keepdim=True)

        def retrieve_elements_from_indices(tensor, indices):
            flattened_tensor = tensor.flatten(start_dim=1)
            output = flattened_tensor.gather(dim=1, index=indices.flatten(start_dim=1)).view_as(indices)
            return torch.sum(output, dim=1, keepdim=True) / 3.

        var_blur = torch.clamp(var_blur, min=0)
        hdr_blur += retrieve_elements_from_indices(hdr, indices)
        den_blur += retrieve_elements_from_indices(hdr + alpha * (den - hdr), indices)

        t = torch.abs(den_blur - hdr_blur) / (torch.sqrt(var_blur) + 1e-6)
        return alpha * 0.5 * (1 - torch.erf(params[0] * (t - params[1]) / np.sqrt(2))), t
    

    def forward(self, img, infer=False):
        transfer = AtanTransferFunction()
        hdr = img['hdr']
        den = img['den']
        var = img['var']
        sure = img['sure']

        # Concatenate ||x-y||^2 and 2*sigma^2*f'(x)
        # Apply Atan Transfer Function
        # -----------------------------------------
        sqerr = torch.square(hdr - den)

        fea = ['hdr', 'den', 'var', 'sure']
        random.shuffle(fea)
        input = torch.cat(tuple(transfer.forward(img[f]) for f in fea), dim=1)
        input = torch.cat((input, transfer.forward(sqerr), transfer.forward(sure + var - sqerr)), dim=1)
        # input = torch.cat((input, transfer.forward(var), transfer.forward(sure), transfer.forward(sqerr), transfer.forward(sure + var - sqerr)), dim=1)

        # Residual Layers and Target Output
        # -----------------------------------------
        x = self.conv_i(input)
        x = x_skip = relu(x)

        x = self.res_1_conv_1(x)
        x = self.res_1_conv_2(relu(x)) + x_skip
        x = x_skip = relu(x)

        x = self.res_2_conv_1(x)
        x = self.res_2_conv_2(relu(x)) + x_skip
        x = relu(x)

        x = self.conv_o(x)

        # Compute Alpha
        # -----------------------------------------
        x1, x2, x3 = torch.split(x, [3, 3, 3], dim=1)
        alpha = (x1 - x2) / torch.clamp(x3, min=1e-6)
        alpha = torch.clip(alpha, min=0., max=1.)

        # Compute t-Statistic and Scale Alpha
        # -----------------------------------------
        if infer:
            # alpha = torch.ones(1, 1, hdr.shape[2], hdr.shape[3], device=hdr.device)
            alpha_ = alpha.detach().clone()
            alpha, t = self.t_test(alpha, hdr, den, var)
            return hdr + alpha * (den - hdr), alpha_, alpha, t
        return hdr + alpha * (den - hdr)