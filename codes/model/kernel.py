from torch.autograd import Function
import torch
import torch.nn as nn
import torch.nn.functional as F
import sys
sys.path.append('.')
sys.path.append('..')

# from kernel_functions import test_cc

# class _TestFunction(Function):
#     @staticmethod
#     def forward(ctx, x, y):
#         return test_cc.forward(x, y)

# class Test(torch.nn.Module):
#     def __init__(self):
#         super(Test, self).__init__()
    
#     def forward(self, inputA, inputB):
#         return _TestFunction.apply(inputA, inputB)
# print(test_cc.test_cc(torch.ones((2, 2)), 2 * torch.ones((2, 2))))

# should implement in c++, unfold cost too much memory and time
class Kernel_OP_py(nn.Module):
    def __init__(self, kernel_size):
        super().__init__()
        self.kernel_size = kernel_size
        self.epsilon = 1e-4

    def calc_kernel_unfold(self, aff_b: torch.Tensor, aff_c: torch.Tensor, aff_f: torch.Tensor):
        """
        b[bs, 1, h, w]
        c[bs, 1, h, w]
        f[bs, fea_dim, h, w]

        kernel weights [bs, nxn, h, w]
        """
        bs, fea_dim, height, width = aff_f.shape
        fi = F.unfold(aff_f, kernel_size=self.kernel_size, padding=self.kernel_size//2)
        fi = fi.view(-1, fea_dim, self.kernel_size**2, height, width)
        fo = aff_f.unsqueeze(dim=4).repeat(1, 1, 1, 1, self.kernel_size**2).permute(0, 1, 4, 2, 3)

        weight = torch.exp(-torch.sum((fi - fo)**2, dim=1) / (aff_b + self.epsilon))

        N = bs * height * width  
        indices= (
            torch.LongTensor([int(i / (height*width)) for i in range(N)]),
            torch.LongTensor([int(self.kernel_size**2 // 2)]).repeat(N),
            torch.LongTensor([int(i % (height*width) / width) for i in range(N)]),
            torch.LongTensor([int(i % (height*width) % width) for i in range(N)]),
        )
        weight = weight.index_put(indices, torch.flatten(aff_c), accumulate=False)
        weight = weight / (torch.sum(weight, dim=1, keepdim=True) + self.epsilon)
        return weight


    def calc_kernel_loop(self, aff_b: torch.Tensor, aff_c: torch.Tensor, aff_f: torch.Tensor):
        bs, fea_dim, height, width = aff_f.shape
        # def norm2(a, b):
        #     return ((a - b)**2).sum()
        k_sq = self.kernel_size**2
        half_k = self.kernel_size // 2
        weight = torch.zeros(bs, k_sq, height, width)
        for iib in range(bs):
            for iih in range(height):
                for iiw in range(width):

                    for iio in range(-half_k, half_k+1, 1):
                        xxo = iiw + iio
                        if (xxo < 0 or xxo > width - 1):
                            continue
                        for jjo in range(-half_k, half_k+1, 1):
                            yyo = iih + jjo
                            if (yyo < 0 or yyo > height - 1):
                                continue
                            kernel_idx = (iio + half_k) + (jjo + half_k) * self.kernel_size
                            if (iio == 0 and jjo == 0):
                                weight[iib, kernel_idx, iih, iiw] = aff_c[iib, 0, iih, iiw]
                            else:
                                weight[iib, kernel_idx, iih, iiw] = torch.exp(-((aff_f[iib,:,iih,iiw] - aff_f[iib,:,yyo,xxo])**2).sum()/(aff_b[iib,0,iih,iiw] + 1e-8))
        return weight


    def kernel_filter_loop(self, radiance, kernel):
        BB, CC, HH, WW = radiance.shape
        from math import sqrt
        k_size = int(sqrt(kernel.shape[1]))
        half_k = k_size // 2

        ret = torch.zeros_like(radiance)

        for bb in range(BB):
            for cc in range(CC):
                for hh in range(HH):
                    for ww in range(WW):

                        kerner_sum = 0.0
                        for jjo in range(-half_k, half_k+1):
                            yyo = hh + jjo
                            if (yyo < 0 or yyo > HH - 1):
                                continue
                            for iio in range(-half_k, half_k+1):
                                xxo = ww + iio
                                if (xxo < 0 or xxo > WW - 1):
                                    continue
                                
                                kernel_idx = (iio + half_k) + (jjo + half_k) * k_size
                                ret[bb, cc, hh, ww] += radiance[bb, cc, yyo, xxo] * kernel[bb, kernel_idx, hh, ww]
                                kerner_sum += kernel[bb, kernel_idx, hh, ww]
                        ret[bb, cc, hh, ww] /= kerner_sum + 1e-8
        return ret