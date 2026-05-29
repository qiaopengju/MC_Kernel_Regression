import torch
import torch.nn as nn
import torch.nn.functional as F

import sys
sys.path.append('.')

from utils.utils import *
from kernelOp import Kernel_OP
# from model.kernel import Kernel_Op


def conv_block(in_ch, out_ch, kernel_size, stride=1, dilation=1, padding=0, padding_mode='zeros', act_type='relu', groups=1, inplace=True):
    c = nn.Conv2d(in_ch, out_ch, kernel_size=kernel_size, stride=stride, dilation=dilation, padding=padding,
                  padding_mode=padding_mode, groups=groups)
    if act_type == 'relu':
        a = nn.ReLU(inplace=inplace)
        return nn.Sequential(c, a)
    elif act_type == 'none':
        a = None
        return nn.Sequential(c)


class Kernel_base(nn.Module):
    def __init__(self, kernel_size) -> None:
        super().__init__()
        self.kernel_size = kernel_size

        self.feature = [
            'default',
            'colorVariance',
            'albedo',
            'albedoVariance',
            'diffuse',
            'diffuseVariance',
            'normal',
            'normalVariance',
            'specular',
            'specularVariance',
            # 'depth',
            # 'depthVariance',
            # 'visibility',
            # 'visibilityVariance',
        ]
        self.fea_ire = [
            'albedo',
            'normal',
            # 'depth',
            # 'visibility',
        ]
        self.fea_rel = [
            'default',
            'colorVariance',
            'albedoVariance',
            'diffuse',
            'diffuseVariance',
            'normalVariance',
            'specular',
            'specularVariance',
            # 'depthVariance',
            # 'visibilityVariance'
        ]
    

    def forward(self, img):
        pass


class Kernel_regression(Kernel_base):
    def __init__(self, embedding_width, feature_dimension=12, kernel_size=11):
        super(Kernel_regression, self).__init__(kernel_size)

        self.fea_dim = feature_dimension
        unet_layers = [64, 64, 64, 80, 96]
        # unet_layers = [64, 64, 128, 128, 256]
        self.model = nn.Sequential(
            MLP([20, embedding_width]),
            nn.ReLU(inplace=True),
            UNet(embedding_width, unet_layers),
            MLP([unet_layers[0], feature_dimension+2]),
        )


    def forward(self, img, DEBUG=False):
        radiance = img['default']
        X_input = torch.cat(tuple([forward_trans(img[c], type=c) for c in self.feature]), dim=1)
        affinity = self.model(X_input)
        affinity = torch.pow(affinity, 2)

        aff_b = affinity[:,self.fea_dim:self.fea_dim+1]
        aff_c = affinity[:,self.fea_dim+1:self.fea_dim+2]
        aff_f = affinity[:,:self.fea_dim]

        weights = Kernel_OP(self.kernel_size).cal_kernel(aff_b, aff_c, aff_f)
        ret = Kernel_OP.kernel_filter(radiance, weights)

        if DEBUG:
            return ret, weights
        return ret
    

class Kernel_feature_ablation(Kernel_base):
    def __init__(self, denoiser, embedding_width) -> None:
        super().__init__(denoiser.kernel_size)
        self.fea_dim = denoiser.fea_dim
        layers = [64, 64, 128, 128, 256]

        out_feat = 5+self.kernel_size**2
    
        self.encoder = nn.Sequential(
            *list((list(denoiser.children())[0].children()))[:2],
            MLP([64, 128, out_feat])
        )


    def get_bandwidth(self, aff_b, spp_map):
        return torch.exp(-torch.pow(spp_map, 1/5) / (aff_b + 1e-8))
    
    
    def apply_weights(self, weights, value):
        _, c, h, w = value.shape
        r = self.kernel_size // 2
        value = F.unfold(value, kernel_size=self.kernel_size, padding=r).view(-1, c, self.kernel_size**2, h, w)
        return (weights * value).sum(2).view(-1, c, h, w)
        # return Kernel_OP(self.kernel_size).kernel_filter(value, weights)
    
    
    def forward(self, img, DEBUG=False, t_test=False, inferK=None):
        inferK = self.kernel_size
        radiance = img['default']
        X_input = torch.cat(tuple([forward_trans(img[c], type=c) for c in self.feature]), dim=1)

        # aff = torch.pow(self.encoder(X_input), 2)
        aff = self.encoder(X_input)
        # # shrink 4, 5
        [c, b_albedo, b_normal, b_diffuse, b_specular, w_blur] = torch.split(aff, [1, 1, 1, 1, 1, self.kernel_size**2], dim=1)
        c, b_albedo, b_normal, b_diffuse, b_specular = c**2, b_albedo**2, b_normal**2, b_diffuse**2, b_specular**2
        f = torch.cat(tuple(forward_trans(img[c].clone(), type=c) for c in self.feature), dim=1)

        _, _, h, w = img['colorVariance'].shape
        w_blur = F.softmax(w_blur, dim=1).view(-1, 1, self.kernel_size**2, h, w)
        # w_blur = F.softmax(w_blur, dim=1).view(-1, self.kernel_size**2, h, w)
        var = self.apply_weights(w_blur, img['colorVariance'])
        diff_albedo =   ((self.apply_weights(w_blur, img['albedo']) - img['albedo'])**2).mean(1).unsqueeze(1)
        diff_normal =   ((self.apply_weights(w_blur, img['normal']) - img['normal'])**2).mean(1).unsqueeze(1)
        diff_diffuse =  ((self.apply_weights(w_blur, img['diffuse']) - img['diffuse'])**2).mean(1).unsqueeze(1)
        diff_specular = ((self.apply_weights(w_blur, img['specular']) - img['specular'])**2).mean(1).unsqueeze(1)

        # shrink 4
        b = torch.pow(var+1e-6, 0.2) * \
                                    torch.exp(-torch.log1p(diff_diffuse)/(b_diffuse+1e-6) - torch.log1p(diff_specular)/(b_specular+1e-6)) * \
                                    torch.exp(-diff_albedo/(b_albedo+1e-6) - diff_normal/(b_normal+1e-6))

        weights = Kernel_OP(inferK).cal_kernel(b, c, f)
        ret = Kernel_OP(inferK).kernel_filter(radiance, weights)

        if not DEBUG:
            # return ret, f, theta22_inv
            if t_test:
                return ret, b, c, f, var, w_blur
            return ret, f
        else:
            return ret, b, f, var, weights


# ==============================================================
# UNet
# ==============================================================
            
class UNet(nn.Module):
    def __init__(self, in_channels, layers=[64, 64, 64, 80, 96]) -> None:
        super().__init__()

        self.down = nn.ModuleList()
        self.up = nn.ModuleList()
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)

        # down
        for channels in layers[:-1]:
            self.down.append(Dual_conv(in_channels, channels, 1))
            in_channels = channels
        # bottleneck
        self.bottleneck = Dual_conv(layers[-2], layers[-1], 1)
        # up
        last = layers[-1]
        for i, channels in enumerate(reversed(layers[:-1])):
            self.up.append(nn.ConvTranspose2d(last, channels, 2, 2))
            self.up.append(Dual_conv(channels*2, channels, 1, relu=i<len(layers)-2))
            last = channels
    

    def forward(self, x):
        skip = []
        for down in self.down:
            x = down(x)
            skip.append(x)
            x = self.maxpool(x)
        x = self.bottleneck(x)
        skip = skip[::-1]
        for i in range(0, len(self.up), 2):
            x = self.up[i](x)
            skipped = skip[i//2]
            x = self.up[i+1](torch.cat((x, skipped), 1))
        return x


class Dual_conv(nn.Module):
    def __init__(self, in_channels, out_channels, padding, relu=True):
        super().__init__()
        # nn.BatchNorm2d(out_channels)

        layers = [
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=padding, padding_mode='zeros'),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True) if relu else nn.LeakyReLU(0.01, inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=padding, padding_mode='zeros'),
        ]
        if relu:
            layers.append(nn.BatchNorm2d(out_channels)),
            layers.append(nn.ReLU(inplace=True))
        self.dual_conv = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.dual_conv(x)


# ==============================================================
# MLP
# ==============================================================

class MLP(nn.Module):
    def __init__(self, layers) -> None:
        super().__init__()
        self.mlp = nn.ModuleList()

        in_channels = layers[0]
        for channels in layers[:-1]:
            self.mlp.append(nn.Conv2d(in_channels, channels, 1, 1))
            self.mlp.append(nn.BatchNorm2d(channels))
            self.mlp.append(nn.ReLU(inplace=True))
            in_channels = channels
        self.mlp.append(
            nn.Conv2d(in_channels, layers[-1], 1, 1)
        )
    

    def forward(self, x):
        for layer in self.mlp:
            x = layer(x)
        return x


# ==============================================================
# ResNet
# ==============================================================
class BasicBlock(nn.Module):
    """Basic Block for resnet"""
    expansion = 1

    def __init__(self, in_feat, out_feat, stride=1):
        super().__init__()

        # residual function
        self.residual_function = nn.Sequential(
            nn.Conv2d(in_feat, out_feat, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_feat),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_feat, out_feat * BasicBlock.expansion, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_feat * BasicBlock.expansion)
        )

        # shortcut
        self.shortcut = nn.Sequential()

        # the shortcut output dimension is not the same with residual function
        # use 1*1 convolution to match the dimension
        if stride != 1 or in_feat != BasicBlock.expansion * out_feat:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_feat, out_feat * BasicBlock.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_feat * BasicBlock.expansion)
            )
        
    def forward(self, x):
        return nn.ReLU(inplace=True)(self.residual_function(x) + self.shortcut(x))


class BottleNeck(nn.Module):
    """Residual block for resnet over 50 layers"""
    expansion = 1
    def __init__(self, in_feat, out_feat, stride=1):
        super().__init__()
        self.residual_function= nn.Sequential(
            nn.Conv2d(in_feat, out_feat, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_feat),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_feat, out_feat, stride=stride, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_feat),
            nn.Conv2d(out_feat, out_feat * BottleNeck.expansion, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_feat * BottleNeck.expansion)
        )

        # shortcut
        self.shortcut = nn.Sequential()

        # the shortcut output dimension is not the same with residual function
        # use 1*1 convolution to match the dimension
        if stride != 1 or in_feat != BottleNeck.expansion * out_feat:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_feat, out_feat * BottleNeck.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_feat * BottleNeck.expansion)
            )
        
    def forward(self, x):
        return nn.ReLU(inplace=True)(self.residual_function(x) + self.shortcut(x))


class ResNet(nn.Module):
    def __init__(self, block, num_block, in_feat, out_feat, layer_channels=[64, 128, 256, 512]):
        super().__init__()

        self.conv1 = nn.Sequential(
            nn.Conv2d(in_feat, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )
        self.in_feat = 64
        self.out_feat = out_feat

        self.conv2_x = self._make_layers(block, layer_channels[0], num_block[0], 1)
        self.conv3_x = self._make_layers(block, layer_channels[1], num_block[1], 1)
        self.conv4_x = self._make_layers(block, layer_channels[2], num_block[2], 1)
        self.conv5_x = self._make_layers(block, layer_channels[3], num_block[3], 1)
    
    
    def _make_layers(self, block, out_feat, num_blocks, stride):
        """make resnet layers(by layer i didnt mean this 'layer' was the
        same as a neuron netowork layer, ex. conv layer), one layer may
        contain more than one residual block
        Args:
            block: block type, basic block or bottle neck block
            out_channels: output depth channel number of this layer
            num_blocks: how many blocks per layer
            stride: the stride of the first block of this layer
        Return:
            return a resnet layer
        """

        # we have num_block blocks per layer, the first block
        # could be 1 or 2, other blocks would always be 1
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_feat, out_feat, stride))
            self.in_feat = out_feat * block.expansion

        return nn.Sequential(*layers)
    
    
    def forward(self, x):
        output = self.conv1(x)
        output = self.conv2_x(output)
        output = self.conv3_x(output)
        output = self.conv4_x(output)
        output = self.conv5_x(output)

        return output