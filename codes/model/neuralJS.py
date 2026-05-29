import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.optim import lr_scheduler
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from tqdm import tqdm
import argparse
import sys

sys.path.append('./codes')

from model.model import *
from utils.loss import *
from utils.utils import *
from dataset import *

def fmaxf(x, y):
    return torch.maximum(x, torch.ones_like(x) * y)

class JSNet(nn.Module):
    def __init__(self, window=15) -> None:
        super().__init__()
        self.p = window
        # self.model = nn.Sequential(
        #     # UNet(10, [32, 64, 128]),
        #     # nn.Conv2d(32, self.p**2+1, 3, padding=1),
        #     UNet(7, [32, 64, 128]),
        #     nn.Conv2d(32, self.p**2, 3, padding=1),
        # )
        self.model = nn.Sequential(
            # encoder
            nn.Conv2d(7, 32, 3, 1, 1),
            # nn.Conv2d(10, 32, 3, 1, 1),
            nn.ReLU(),
            nn.Conv2d(32, 32, 3, 1, 1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            # UNet
            UNet(32, [32, 64, 128]),
            # decoder
            nn.ConvTranspose2d(32, 32, 2, 2),
            # nn.Conv2d(32, self.p**2+1, 3, 1, 1),
            nn.Conv2d(32, self.p**2, 3, 1, 1),
        )


    def JSCombiner(self, X, Y, shrinkage):
        return Y + shrinkage * (X - Y)
    
    
    def calc_shrinkage(self, X, Y, sigma2):
        df = np.float32(self.p - 2)
        sse = (X - Y) * (X - Y)
        return fmaxf(1.0 - (df * sigma2 ) / fmaxf(sse, 1e-5), 0.0)


    def forward(self, img, DEBUG=False):
        # X, variance, olsA, olsB = img['default'], img['colorVariance'], img['olsA'], img['olsB']
        # _, _, h, w = variance.shape
        # X_input = torch.cat((X, variance, olsA, olsB), dim=1)
        # out = self.model(X_input)

        # sigmod = nn.Sigmoid()
        # relu = nn.ReLU()
        # weights, alpha = relu(out[:,:self.p**2]), sigmod(out[:,self.p**2:])
        # Y = olsA * alpha + olsB * (1.0 - alpha)

        T = LogTransferFunction()
        X, variance, Y = img['default'], img['colorVariance'], img['olsA']
        _, _, h, w = variance.shape
        # X_input = torch.cat((X, variance, Y), dim=1)
        X_input = torch.cat((T.forward(X), T.forward(variance), T.forward(Y)), dim=1)
        relu = nn.ReLU()
        weights = relu(self.model(X_input))

        weights = weights / fmaxf(torch.sum(weights, dim=1, keepdim=True), 1e-5)
        variance = F.unfold(variance, kernel_size=self.p, padding=self.p//2).view(-1, self.p**2, h, w)
        variance = (weights * variance).sum(1).view(-1, 1, h, w)
        shrinkage = self.calc_shrinkage(X, Y, variance)
        ret = self.JSCombiner(X, Y, shrinkage)
        if DEBUG:
            return ret, shrinkage
        return ret