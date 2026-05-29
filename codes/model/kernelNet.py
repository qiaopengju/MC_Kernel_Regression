import torch
import torch.nn as nn
import torch.nn.functional as F

import sys
sys.path.append('.')

from utils.utils import *
from kernelOp import Kernel_OP
# from model.kernel import Kernel_Op


# conv norm activation
def conv_block(in_ch, out_ch, kernel_size, stride=1, dilation=1, padding=0, padding_mode='zeros', act_type='relu', groups=1, inplace=True):
    c = nn.Conv2d(in_ch, out_ch, kernel_size=kernel_size, stride=stride, dilation=dilation, padding=padding,
                  padding_mode=padding_mode, groups=groups)
    if act_type == 'relu':
        a = nn.ReLU(inplace=inplace)
        return nn.Sequential(c, a)
    elif act_type == 'none':
        a = None
        return nn.Sequential(c)

NET_FEATURE = [
    'default',
    'colorVariance',
    'albedo',
    'albedoVariance',
    # 'diffuse',
    # 'diffuseVariance',
    'normal',
    'normalVariance',
    # 'specular',
    # 'specularVariance',
    'depth',
    'depthVariance',
]


class Kernel_base(nn.Module):
    def __init__(self, kernel_size) -> None:
        super().__init__()
        self.kernel_size = kernel_size


    def forward(self, img):
        pass


class Kernel_consistent_regression(Kernel_base):
    def __init__(self, fea_dim, kernel_size, shrink_by_spp=False) -> None:
        super().__init__(kernel_size)
        self.fea_dim = fea_dim
        self.var_kernel_size = 5
        self.shrink_by_spp = shrink_by_spp
        resnet_channels = [128, 128, 128, 128]

        # out_feat = fea_dim+5+self.kernel_size**2 if shrink_by_spp else fea_dim+2 # shrink 4 5
        out_feat = fea_dim+2+self.kernel_size**2 if shrink_by_spp else fea_dim+2 # shrink 4 5

        self.conv1 = conv_block(14, 128, kernel_size=1, act_type='relu')
        self.conv3 = conv_block(14, 128, kernel_size=3, padding=1, padding_mode='reflect', act_type='relu')
        self.conv5 = conv_block(14, 128, kernel_size=5, padding=2, padding_mode='reflect', act_type='relu')
        self.conv_map = conv_block(128*3, 128, kernel_size=1, act_type='relu')
    
        self.encoder = nn.Sequential(
            ResNet(
                BasicBlock,
                num_block=[2,2,2,2],
                in_feat=128,
                out_feat=out_feat,
                layer_channels=resnet_channels
            ),
            nn.ReLU(),
            conv_block(resnet_channels[-1], 256, kernel_size=3, padding=1, padding_mode='reflect', act_type='relu'),
            conv_block(256, 256, kernel_size=3, padding=1, padding_mode='reflect', act_type='relu'),
            conv_block(256, out_feat, kernel_size=3, padding=1, padding_mode='zeros', act_type='none'),
        )
       

    def apply_weights(self, weights, value):
        return Kernel_OP(self.kernel_size).kernel_filter(value, F.softmax(weights, dim=1))
    
    
    def forward(self, img, inferK=None, DEBUG=False):
        if not inferK:
            inferK = self.kernel_size
        radiance = img['default']
        img['depth'] = preprocess_depth(img['depth'])
        
        x = torch.cat(tuple([forward_trans(img[c], type=c) for c in NET_FEATURE]), dim=1)

        n1 = self.conv1(x)
        n3 = self.conv3(x)
        n5 = self.conv5(x)
        out = self.conv_map(torch.cat([n1, n3, n5], dim=1))
        aff = self.encoder(out)

        if self.shrink_by_spp:
            [c, theta22, f, w_sigma] = torch.split(aff, [1, 1, self.fea_dim, self.kernel_size**2], dim=1)
            c, theta22 = c**2, theta22**2
            var = self.apply_weights(w_sigma, img['colorVariance'])
            b = torch.pow(1e2*var / (theta22 + 1e-5) + 1e-6, 0.2)

        else:
            b, c, f = aff[:,0:1]**2, aff[:,1:2]**2, aff[:,2:self.fea_dim+2]

        # weights = Kernel_OP(self.kernel_size).cal_kernel(b, c, f)
        weights = Kernel_OP(inferK).cal_kernel(b, c, f)
        ret = self.apply_weights(weights, radiance)

        if DEBUG:
            return ret, f, b, var, weights
        return ret


class T_test(nn.Module):
    def __init__(self, denoiser: Kernel_consistent_regression) -> None:
        super(T_test, self).__init__()
        self.denoiser = denoiser
        self.kernel_size = denoiser.kernel_size
        # f:12 X:3 Y:3 b:1 t-test: 3
        self.model = nn.Sequential(
            MLP([22, 32]),
            nn.ReLU(),
            UNet(32, [32, 64, 128]),
            nn.ReLU(),
            MLP([32, 16, 1]),
            nn.ReLU(),
        )
        freeze_model(self.denoiser)


    def apply_weights(self, weights, value):
        return Kernel_OP(self.kernel_size).kernel_filter(value, weights)
    
    
    def t_test(self, X, Y, var, w):
        X_blur = self.apply_weights(w, X)
        Y_blur = self.apply_weights(w, Y)
        var_blur = self.apply_weights(w, var)
        t2 = (X_blur - Y_blur)**2 / (var_blur + 1e-6)
        return t2


    def forward(self, img, DEBUG=False, eps=0.5, inferK=None):
        if inferK == None:
            inferK = self.kernel_size
        with torch.no_grad():
            Y, b, c, f, var, w = self.denoiser.forward(img, t_test=True, inferK=inferK)
        X = img['default']
        t = self.t_test(X, Y, var, w)
        X_input = torch.cat((
            forward_trans(X, type='color'),
            forward_trans(Y, type='color'),
            f,
            b,
            t
        ), dim=1)
        alpha = self.model(X_input)
        # b_shrink = b * torch.exp(-alpha * t).mean(1).unsqueeze(1)
        b_shrink = b * 0.5 * (1 - torch.erf(2.0 * (t - alpha) / np.sqrt(2.0))).mean(1).unsqueeze(1)

        # weights = Kernel_OP(self.kernel_size).cal_kernel(b_shrink, c, f)
        weights = Kernel_OP(inferK).cal_kernel(b_shrink, c, f)
        ret = Kernel_OP.kernel_filter(X, weights)
        if DEBUG:
            return ret, b_shrink, f, t, weights
        else:
            return ret, b_shrink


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