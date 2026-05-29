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
    

class Kernel_denoiser_2feature(Kernel_base):
    def __init__(self, embedding_width, fea_dim, kernel_size) -> None:
        super().__init__(kernel_size)
        self.fea_dim = fea_dim
        layers_f = [32, 32, 64, 64, 80]
        layers_b_c = [64, 64, 64, 64]

        self.encoder_f = nn.Sequential(
            MLP([20, embedding_width]),
            nn.ReLU(),
            UNet(embedding_width, layers_f),
            MLP([layers_f[0], fea_dim]),
            # nn.ReLU(),
        )
        self.encoder_b_c = nn.Sequential(
            MLP([21, embedding_width]),
            nn.ReLU(),
            ResNet(
                BasicBlock,
                num_block=[1, 2, 2, 1],
                in_feat=embedding_width,
                out_feat=2,
                layer_channels=layers_b_c
            ),
            nn.ReLU(),
            MLP([layers_b_c[-1], 2]),
            # nn.ReLU(),
        )
    
    
    def forward(self, img):
        radiance = img['default']
        X_ire = torch.cat(tuple([forward_trans(img[c], type=c) for c in self.fea_ire]), dim=1)
        X_rel = torch.cat(tuple([forward_trans(img[c], type=c) for c in self.fea_rel]), dim=1)

        aff_f = torch.pow(self.encoder_f(X_ire), 2)
        aff = torch.pow(self.encoder_b_c(X_rel), 2)
        aff_b = aff[:,0:1]
        aff_c = aff[:,1:2]

        weights = Kernel_OP(self.kernel_size).cal_kernel(aff_b, aff_c, aff_f)
        ret = Kernel_OP.kernel_filter(radiance, weights)

        return ret

class Kernel_Net(Kernel_base):
    def __init__(self, fea_dim, kernel_size, shrink=False) -> None:
        super().__init__(kernel_size)
        self.fea_dim = fea_dim
        self.var_kernel_size = 5
        self.shrink = shrink
        self.feature = [
            'default',
            'colorVariance',
            'albedo',
            'albedoVariance',
            'normal',
            'normalVariance',
            'depth',
            'depthVariance',
        ]

        out_cc = fea_dim+6+self.kernel_size**2 if self.shrink else fea_dim+2
        self.conv1 = conv_block(14, 128, kernel_size=1, act_type='relu')
        self.conv3 = conv_block(14, 128, kernel_size=3, padding=1, act_type='relu')
        self.conv5 = conv_block(14, 128, kernel_size=5, padding=2, act_type='relu')
        self.conv_map = conv_block(128*3, 128, kernel_size=1, act_type='relu')
        resnet_layers = [128, 128, 128, 128]
        self.encoder = nn.Sequential(
            ResNet(
                BasicBlock,
                num_block=[2,2,2,2],
                in_feat=128,
                out_feat= out_cc,
                layer_channels= resnet_layers
            ),
            nn.ReLU(),
            conv_block(resnet_layers[-1], 256, kernel_size=3, padding=1, padding_mode='reflect', act_type='relu'),
            conv_block(256, 256, kernel_size=3, padding=1, padding_mode='reflect', act_type='relu'),
            conv_block(256, out_cc, kernel_size=3, padding=1, padding_mode='zeros', act_type='none')
        )


    def apply_weights(self, weights, value):
        return Kernel_OP(self.kernel_size).kernel_filter(value, F.softmax(weights, dim=1))


    def forward(self, img, inferK=None, DEBUG=False):
        if not inferK:
            inferK = self.kernel_size
        radiance = img['default']
        img['depth'] = preprocess_depth(img['depth'])
        
        x = torch.cat(tuple([forward_trans(img[c], type=c) for c in self.feature]), dim=1)

        n1 = self.conv1(x)
        n3 = self.conv3(x)
        n5 = self.conv5(x)
        out = self.conv_map(torch.cat([n1, n3, n5], dim=1))
        aff = self.encoder(out)

        if self.shrink:
            [c, bVar, bA, bN, bD, bR, f, w_sigma] = torch.split(aff, [1, 1, 1, 1, 1, 1, self.fea_dim, self.kernel_size**2], dim=1)
            c, bVar, bA, bN, bD, bR = c**2, bVar**2, bA**2, bN**2, bD**2, bR**2
            bVar = torch.clamp(bVar, min=5e-2)
            var = self.apply_weights(w_sigma, img['colorVariance'])
            diff_A = torch.square(self.apply_weights(w_sigma, img['albedo']) - img['albedo']).mean(1).unsqueeze(1)
            diff_N = torch.square(self.apply_weights(w_sigma, img['normal']) - img['normal']).mean(1).unsqueeze(1)
            diff_D = torch.square(self.apply_weights(w_sigma, img['depth'])  - img['depth']).mean(1).unsqueeze(1)
            diff_R = torch.square(self.apply_weights(w_sigma, img['default'])  - img['default']).mean(1).unsqueeze(1)
            b = torch.pow(var/bVar + 1e-6, 0.2) * \
                torch.exp(-torch.log1p(diff_R / (bR + 1e-6))) * \
                torch.exp(-diff_A/(bA+1e-6) - diff_D/(bD+1e-6) - diff_N/(bN+1e-6))

        else:
            b, c, f = aff[:,0:1]**2, aff[:,1:2]**2, aff[:,2:self.fea_dim+2]

        # weights = Kernel_OP(self.kernel_size).cal_kernel(b, c, f)
        weights = Kernel_OP(inferK).cal_kernel(b, c, f)
        ret = self.apply_weights(weights, radiance)

        if DEBUG:
            return ret, b, f, var, weights, torch.exp(-diff_A/(bA+1e-6) - diff_D/(bD+1e-6) - diff_N/(bN+1e-6)), torch.pow(var/bVar + 1e-6, 0.2), torch.exp(-torch.log1p(diff_R / (bR + 1e-6)))
        return ret, f


class Kernel_consistent_regression(Kernel_base):
    def __init__(self, embedding_width, fea_dim, kernel_size, shrink_by_spp=False, is_resnet=False) -> None:
        super().__init__(kernel_size)
        self.fea_dim = fea_dim
        self.var_kernel_size = 5
        self.shrink_by_spp = shrink_by_spp
        # layers = [64, 96, 128, 160, 192]
        layers = [64, 64, 128, 128, 256]
        resnet_channels = [64, 128, 256, 320]

        out_feat = fea_dim+5+self.kernel_size**2 if shrink_by_spp else fea_dim+2 # shrink 4 5
        # out_feat = fea_dim+2+self.kernel_size**2 if shrink_by_spp else fea_dim+2 # AMISE
    
        if is_resnet:
            self.encoder = nn.Sequential(
                ResNet(
                    BasicBlock,
                    num_block=[2,2,2,2],
                    in_feat=20,
                    out_feat=fea_dim+5+self.kernel_size**2,
                    layer_channels=resnet_channels
                ),
                nn.ReLU(),
                # MLP([382, 256, fea_dim+5+self.kernel_size**2])
                MLP([resnet_channels[-1], 256, out_feat])
            )
        else:
            self.encoder = nn.Sequential(
                MLP([20, 64, embedding_width]),
                # nn.ReLU(),
                UNet(embedding_width, layers),
                MLP([layers[0], 128, out_feat]),                                              # two stage
                # MLP([layers[0], 128, fea_dim+2+self.kernel_size**2]),                                              # gaussian AMISE
                # MLP([layers[0], 128, fea_dim+5+self.kernel_size**2]),                                              # shrink 4 5
                # MLP([layers[0], 128, fea_dim+6+self.kernel_size**2]),                                              # shrink 6
                # MLP([layers[0], fea_dim+2]),                                                                  # n^1/5 & shrink by gaussian JS
                # MLP([layers[0], fea_dim+2+self.var_kernel_size**2]),                                          # n^1/5 shrink by JS
                # MLP([layers[0], fea_dim+4 if self.shrink_by_spp else fea_dim+2]),                             # shrink by erf
                # MLP([layers[0], fea_dim+5+self.var_kernel_size**2 if self.shrink_by_spp else fea_dim+2]),     # shrink by var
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
        if not inferK:
            inferK = self.kernel_size
        radiance = img['default']
        X_input = torch.cat(tuple([forward_trans(img[c], type=c) for c in self.feature]), dim=1)

        # aff = torch.pow(self.encoder(X_input), 2)
        aff = self.encoder(X_input)
        if self.shrink_by_spp:
            # # AMISE 
            # theta22_inv, c, f , w_blur = aff[:,0:1], torch.abs(aff[:,1:2]), aff[:,2:self.fea_dim+2], aff[:,self.fea_dim+2:]
            # _, _, h, w = img['colorVariance'].shape
            # r = self.kernel_size // 2
            # w_blur = F.softmax(w_blur, dim=1).view(-1, 1, self.kernel_size**2, h, w)
            # var = F.unfold(img['colorVariance'], kernel_size=self.kernel_size, padding=r).view(-1, 1, self.kernel_size**2, h, w)
            # var = (w_blur * var).sum(2).view(-1, 1, h, w)

            # # add eps
            # eps = torch.ones_like(var) * 1e-6
            # b = torch.pow(torch.maximum(var, eps), 0.2) * torch.pow(torch.maximum(theta22_inv**2, eps), 0.2)

            # # gaussian AMISE
            # c, f , w_var = torch.abs(aff[:,0:1]), aff[:,1:self.fea_dim+1], aff[:,self.fea_dim+1:]
            # _, _, h, w = img['colorVariance'].shape
            # r = self.kernel_size // 2
            # w_var = F.softmax(w_var, dim=1).view(-1, 1, self.kernel_size**2, h, w)
            # var = F.unfold(img['colorVariance'], kernel_size=self.kernel_size, padding=r).view(-1, 1, self.kernel_size**2, h, w)
            # var = (w_var * var).sum(2).view(-1, 1, h, w)

            # # shrink 4, 5
            c, b_albedo, b_normal, b_diffuse, b_specular, f, w_blur = aff[:,0:1]**2, aff[:,1:2]**2, aff[:,2:3]**2, aff[:,3:4]**2, aff[:,4:5]**2, aff[:,5:self.fea_dim+5], aff[:,self.fea_dim+5:]
            # shrink 6
            # c, b_albedo, b_normal, b_diffuse, b_specular, b_denoised, f, w_blur = aff[:,0:1]**2, aff[:,1:2]**2, aff[:,2:3]**2, aff[:,3:4]**2, aff[:,4:5]**2, aff[:,5:6]**2, aff[:,6:self.fea_dim+6], aff[:,self.fea_dim+6:]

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

            # # shrink 5
            # b = torch.pow(var+1e-6, 0.2) / torch.pow(img['spp'], 0.2) * \
            #                             torch.exp(-torch.log1p(diff_diffuse)/(b_diffuse+1e-6) - torch.log1p(diff_specular)/(b_specular+1e-6)) * \
            #                             torch.exp(-diff_albedo/(b_albedo+1e-6) - diff_normal/(b_normal+1e-6))

            # # shrink 6
            # b = torch.pow(var+1e-6, 0.2) * \
            #                             torch.exp(-torch.log1p(diff_diffuse)/(b_diffuse+1e-6) - torch.log1p(diff_specular)/(b_specular+1e-6)) * \
            #                             torch.exp(-diff_albedo/(b_albedo+1e-6) - diff_normal/(b_normal+1e-6))
            # with torch.no_grad():
            #     weights_ = Kernel_OP(self.kernel_size).cal_kernel(b, c, f)
            #     Y = Kernel_OP.kernel_filter(radiance, weights_)
            # diff_denoised = torch.mean((Y - radiance)**2, dim=1).unsqueeze(1)
            # b = b * torch.exp(-torch.log1p(diff_denoised/(var+1e-6)) / (b_denoised+1e-6))

            # # shrink b spp^1/5 by JS
            # b, c, f, w_var = aff[:,0:1]**2, aff[:,1:2]**2, aff[:,2:self.fea_dim+2]**2, aff[:,self.fea_dim+2:]
            # _, _, h, w = img['colorVariance'].shape
            # r = self.var_kernel_size // 2
            # w_var = F.softmax(w_var, dim=1).view(-1, 1, self.var_kernel_size**2, h, w)
            # var = F.unfold(img['colorVariance'], kernel_size=self.var_kernel_size, padding=r).view(-1, 1, self.var_kernel_size**2, h, w)
            # var = (w_var * var).sum(2).view(-1, 1, h, w)
            # with torch.no_grad():
            #     weights_ = Kernel_OP(self.kernel_size).cal_kernel(b/torch.pow(img['spp'], 1/5), c, f)
            #     ret_ = Kernel_OP.kernel_filter(radiance, weights_)
            # rho = torch.maximum(1 - var/(torch.mean((ret_ - img['default'])**2, dim=1).unsqueeze(1) + 1e-5), torch.zeros_like(var))
            # b = (b + rho * (1e-6 - b)) / torch.pow(img['spp'], 1/5)
        else:
            b, c, f = aff[:,0:1]**2, aff[:,1:2]**2, aff[:,2:self.fea_dim+2]

        # weights = Kernel_OP(self.kernel_size).cal_kernel(b, c, f)
        weights = Kernel_OP(inferK).cal_kernel(b, c, f)
        ret = Kernel_OP(inferK).kernel_filter(radiance, weights)

        if not self.shrink_by_spp:
            if not DEBUG:
                return ret, f
            else:
                return ret, b, f, None, weights
        else:
            if not DEBUG:
                # return ret, f, theta22_inv
                if t_test:
                    return ret, b, c, f, var, w_blur
                return ret, f
            else:
                return ret, b, f, var, weights


class T_test(nn.Module):
    def __init__(self, denoiser: Kernel_consistent_regression) -> None:
        super(T_test, self).__init__()
        self.denoiser = denoiser
        self.kernel_size = self.denoiser.kernel_size
        # f:12 X:3 Y:3 var:1
        self.encoder = nn.Sequential(
            nn.Conv2d(19, 32, 1),
            nn.ReLU(),
            UNet(32, [32, 16, 128]),
            nn.ReLU(),
            nn.Conv2d(32, self.kernel_size**2, 3, padding=1, padding_mode='reflect'),
            nn.Conv2d(self.kernel_size**2, self.kernel_size**2, 3, padding=1, padding_mode='reflect')
        )
        # f:12 X:3 Y:3 b:1 t-test: 3
        self.model = nn.Sequential(
            MLP([22, 32]),
            nn.ReLU(),
            UNet(32, [32, 64, 128]),
            nn.ReLU(),
            MLP([32, 16, 2]),
            nn.ReLU(),
            # nn.Sigmoid()
        )
        # self.model = nn.Sequential(
        #     MLP([22, 32]),
        #     nn.ReLU(),
        #     UNet(32, [32, 48, 64]),
        #     nn.ReLU(),
        #     MLP([32, 16, 3]),
        #     nn.ReLU(),
        # )
        freeze_model(self.denoiser, show_info=False)


    def apply_weights(self, weights, value):
        # _, c, h, w = value.shape
        # r = self.kernel_size // 2
        # value = F.unfold(value, kernel_size=self.kernel_size, padding=r).view(-1, c, self.kernel_size**2, h, w)
        # return (weights * value).sum(2).view(-1, c, h, w)
        return Kernel_OP(self.kernel_size).kernel_filter(value, weights)
    
    
    def t_test(self, X, Y, var, w):
        X_blur = self.apply_weights(w, X)
        Y_blur = self.apply_weights(w, Y)
        var_blur = self.apply_weights(w, var)
        t = torch.abs(X_blur - Y_blur) / (torch.sqrt(var_blur) + 1e-6)
        # t = torch.abs(torch.log1p(X) - torch.log1p(Y)) / (torch.sqrt(var_blur) + 1e-6)
        # t2 = (X_blur - Y_blur)**2 / (var_blur + 1e-6)
        # t = torch.mean(t, dim=1).unsqueeze(1)
        return t
        # return t2


    def forward(self, img, DEBUG=False, eps=0.5, inferK=None):
        if inferK == None:
            inferK = self.kernel_size
        with torch.no_grad():
            Y, b, c, f, _, _ = self.denoiser.forward(img, t_test=True, inferK=inferK)
        X = img['default']
        var = img['colorVariance']
        w = self.encoder(torch.cat((
            forward_trans(X, type='color'),
            forward_trans(Y, type='color'),
            forward_trans(img['colorVariance'], type='colorVariance'),
            f
        ), dim=1))
        w = F.softmax(w, dim=1)

        t = self.t_test(X, Y, var, w)
        X_input = torch.cat((
            forward_trans(X, type='color'),
            forward_trans(Y, type='color'),
            f,
            b,
            t
        ), dim=1)
        [alpha, beta] = torch.split(self.model(X_input), [1, 1], dim=1)
        # b_shrink = b * torch.exp(-alpha * t).mean(1).unsqueeze(1) # now
        b_shrink = b * 0.5 * (1 - torch.erf(alpha * (t - beta))).mean(1).unsqueeze(1)

        # b_shrink = b * torch.exp(-alpha * t.mean(1).unsqueeze(1))

        # weights = Kernel_OP(self.kernel_size).cal_kernel(b_shrink, c, f)
        weights = Kernel_OP(inferK).cal_kernel(b_shrink, c, f)
        ret = Kernel_OP.kernel_filter(X, weights)
        if DEBUG:
            return ret, b, f, t, weights
        else:
            return ret, b_shrink


class Kernel_contrastive_regression(Kernel_base):
    def __init__(self, encoder, encoder_cc, fea_dim, kernel_size) -> None:
        super().__init__(kernel_size)
        self.fea_dim = fea_dim
        self.encoder = encoder

        freeze_model(encoder)

        self.model_irelative = nn.Sequential(
            self.encoder,
            nn.ReLU(),
            MLP([encoder_cc, fea_dim, fea_dim]),
            nn.ReLU(),
        )
        self.model_relative = nn.Sequential(
            MLP([20, 32]),
            nn.ReLU(),
            UNet(32, [32, 32, 48, 48, 64]),
            MLP([32, 2]),
            nn.ReLU(),
        )
    

    def get_bandwidth(self, aff_b, spp_map):
        return torch.exp(-torch.pow(spp_map, 1/5) / (aff_b + 1e-8))


    def forward(self, img):
        radiance = img['default']
        X_input = torch.cat(tuple([forward_trans(img[c], type=c) for c in self.feature]), dim=1)

        aff_f = self.model_irelative(X_input)
        aff = self.model_relative(X_input)
        aff_b = self.get_bandwidth(aff[:,0:1], img['spp'])
        aff_c = aff[:,1:2]

        weights = Kernel_OP(self.kernel_size).cal_kernel(aff_b, aff_c, aff_f)
        ret = Kernel_OP.kernel_filter(radiance, weights)

        return ret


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