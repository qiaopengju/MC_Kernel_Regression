import torch
import torch.nn as nn
import torch.nn.functional as F
import sys

sys.path.append('../codes')
from model.model import *

def fmaxf(x, y):
    return torch.maximum(x, torch.ones_like(x) * y)

relu = nn.ReLU()
sigmod = nn.Sigmoid()


# ====================JS Net====================
class JSNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.p = 15
        self.model = nn.Sequential(
            UNet(10, [32, 64, 128]),
            nn.Conv2d(32, self.p**2+1, 3, padding=1),
        )


    def JSCombiner(self, X, Y, shrinkage):
        return Y + shrinkage * (X - Y)
    

    def calc_shrinkage(self, X, Y, var):
        df = np.float32(self.p - 2)
        sse = (X - Y) * (X - Y)
        return fmaxf(1.0 - (df * var) / fmaxf(sse, 1e-5), 0.0)


    def forward(self, img):
        # img = torch.nan_to_num(img)
        assert(True not in torch.isnan(img))
        [netImg, variance, netOlsA, netOlsB] = torch.split(img, [3, 1, 3, 3], dim=1)

        X_input = torch.cat((netImg, netOlsA, netOlsB, variance), dim=1)
        netOut = self.model(X_input)
        wgtVar = relu(netOut[:,:self.p**2]) + 1e-4
        alpha = sigmod(netOut[:,self.p**2:])

        _, _, h, w = variance.shape
        wgtVar = wgtVar / (torch.sum(wgtVar, dim=1, keepdim=True) + 1e-5)
        filtered_var = F.unfold(variance, kernel_size=self.p, padding=self.p//2).view(-1, self.p**2, h, w)
        filtered_var = (wgtVar * filtered_var).sum(1).view(-1, 1, h, w)

        ### alpha blending
        yImg = netOlsA * alpha + netOlsB * (1.0 - alpha)

        shrinkage = self.calc_shrinkage(netImg, yImg, filtered_var)
        outImg = self.JSCombiner(netImg, yImg, shrinkage)

        return outImg 


# ====================JS wo alpha Net ====================
class JS_wo_alpha_Net(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.p = 15
        self.model = nn.Sequential(
            # radiance 3, denoised 3, variance 1
            UNet(7, [32, 64, 128]),
            nn.Conv2d(32, self.p**2, 3, padding=1),
            nn.ReLU()
        )


    def JSCombiner(self, X, Y, shrinkage):
        return Y + shrinkage * (X - Y)
    

    def calc_shrinkage(self, X, Y, var):
        df = np.float32(self.p - 2)
        sse = (X - Y) * (X - Y)
        return fmaxf(1.0 - ((df * var)/(sse + 1e-4)), 0.0)


    def forward(self, img, DEBUG=False):
        # img = torch.nan_to_num(img)
        assert(True not in torch.isnan(img))
        [netImg, variance, yImg] = torch.split(img, [3, 1, 3], dim=1)

        X_input = torch.cat((netImg, yImg, variance), dim=1)
        wgtVar = self.model(X_input) + 1e-4

        _, _, h, w = variance.shape
        wgtVar = wgtVar / (torch.sum(wgtVar, dim=1, keepdim=True) + 1e-5)
        filtered_var = F.unfold(variance, kernel_size=self.p, padding=self.p//2).view(-1, self.p**2, h, w)
        filtered_var = (wgtVar * filtered_var).sum(1).view(-1, 1, h, w)


        shrinkage = self.calc_shrinkage(netImg, yImg, filtered_var)
        outImg = self.JSCombiner(netImg, yImg, shrinkage)

        if DEBUG:
            sse = (netImg-yImg)**2
            return outImg, shrinkage, filtered_var, sse, filtered_var/(sse+1e-4), 
        return outImg 