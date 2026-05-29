import torch
import torch.nn as nn
import torch.cuda.amp as amp

def get_loss_function(type, msssim_weights=0.5, shrink_alpha=1.0, shrink_type='l1'):
    if type == 'l1':
        return L1Loss()
    elif type == 'l2':
        return L2Loss()
    elif type == 'relaL2':
        return RelativeL2Loss()
    elif type == 'rmse':
        return RMSELoss()
    elif type == 'mape':
        return MAPELoss()
    elif type == 'smape':
        return SMAPELoss()
    elif type == 'psnr':
        return PSNRLoss()
    # elif type == 'ssim':
    #     return SSIMLoss()
    # elif type == 'msssim':
    #     return MSSSIMLoss(weights=msssim_weights)
    # elif type == 'l1_msssim':
    #     # [Zhao et al., 2018, "Loss Functions for Image Restoration with Neural Networks"]
    #     return MixLoss([L1Loss(), MSSSIMLoss(weights=msssim_weights)], [0.16, 0.84])
    # elif type == 'l1_grad':
    #     return MixLoss([L1Loss(), GradientLoss()], [0.5, 0.5])
    else:
        assert False, 'invalid loss function'

# L1 loss (seems to be faster than the built-in L1Loss)
class L1Loss(nn.Module):
    def forward(self, input, target):
        return torch.abs(input - target).mean()

# L2 (MSE) loss
class L2Loss(nn.Module):
    def forward(self, input, target):
        return ((input - target) ** 2).mean()


class RelativeL2Loss(nn.Module):
    def forward(self, input, target):
        tau = lambda x: torch.sign(x) * torch.log(1 + torch.abs(x))
        return torch.mean((tau(input) - tau(target))**2 / (torch.mean(tau(target), dim=1, keepdim=True)**2 + 0.01))


# rMse loss
class RMSELoss(L2Loss):
    def forward(self, input, target):
        return torch.sqrt(super().forward(input, target))

# MAPE (relative L1) loss
class MAPELoss(nn.Module):
    def forward(self, input, target):
        return (torch.abs(input - target) / (torch.abs(target) + 1e-2)).mean()

# SMAPE (symmetric MAPE) loss
class SMAPELoss(nn.Module):
    def forward(self, input, target):
        return (torch.abs(input - target) / (torch.abs(input) + torch.abs(target) + 1e-2)).mean()

# PSNR loss
class PSNRLoss(nn.Module):
    def forward(self, input, target):
        MSE = L2Loss()
        return 10 * torch.log10(1. / MSE.forward(input, target))

# # SSIM loss
# class SSIMLoss(nn.Module):
#     def __init__(self):
#         super(SSIMLoss, self).__init__()
#         self.ssim = SSIM(data_range=1.)

#     def forward(self, input, target):
#         with amp.autocast(enabled=False):
#             return 1. - self.ssim(input.float(), target.float())

# # MS-SSIM loss
# class MSSSIMLoss(nn.Module):
#     def __init__(self, weights=None):
#         super(MSSSIMLoss, self).__init__()
#         self.msssim = MS_SSIM(data_range=1., weights=weights)

#     def forward(self, input, target):
#         with amp.autocast(enabled=False):
#             return 1. - self.msssim(input.float(), target.float())

# # Gradient loss
# class GradientLoss(nn.Module):
#     def forward(self, input, target):
#         return torch.abs(tensor_gradient(input) - tensor_gradient(target)).mean()

# # Mix loss
# class MixLoss(nn.Module):
#     def __init__(self, losses, weights):
#         super(MixLoss, self).__init__()
#         self.losses    = nn.Sequential(*losses)
#         self.weights = weights

#     def forward(self, input, target):
#         return sum([l(input, target) * w for l, w in zip(self.losses, self.weights)])

# Feature MSE
class FeatureMSE(torch.nn.Module):
    """Feature Mean-Squared Error. Path disentangling loss
    """
    def __init__(self, color='rgb', non_local=True):
        super(FeatureMSE, self).__init__()
        self.color = color
        self.non_local = non_local
        # print('FeatureMSE locality: %s'%('Non-local' if non_local else 'Local'))
    
    def intra_patch_dist(self, b_buffer, ref):
        b, c, h, w = b_buffer.shape
        idx = torch.randperm(h * w)

        ref_1 = ref.permute(0, 2, 3, 1).reshape(b, h * w, 3)
        ref_2 = ref_1[:, idx, :]
        mse_rad_inter = 0.5 * torch.sum(torch.pow(ref_1 - ref_2, 2), dim=2)

        p_1 = b_buffer.permute(0, 2, 3, 1).reshape(b, h * w, c)
        p_2 = p_1[:, idx, :]
        mse_p_inter = 0.5 * torch.sum(torch.pow(p_1 - p_2, 2), dim=2)

        loss = 0.5 * torch.mean(torch.pow(mse_p_inter - mse_rad_inter, 2))
        return loss
    
    def intra_batch_dist(self, b_buffer, ref):
        b, c, h, w = b_buffer.shape
        idx = torch.randperm(b * h * w)

        ref_1 = ref.permute(0, 2, 3, 1).reshape(-1, 3)
        ref_2 = ref_1[idx, :]
        mse_rad_inter = 0.5 * torch.sum(torch.pow(ref_1 - ref_2, 2), dim=1)

        p_1 = b_buffer.permute(0, 2, 3, 1).reshape(-1, c)
        p_2 = p_1[idx, :]
        mse_p_inter = 0.5 * torch.sum(torch.pow(p_1 - p_2, 2), dim=1)

        loss = 0.5 * torch.mean(torch.pow(mse_p_inter - mse_rad_inter, 2))
        return loss
    
    def _tonemap_gamma(self, img):
        img = torch.clamp(img, min=-1)
        return (img / (1 + img)) ** 0.454545

    def forward(self, b_buffer, ref):
        """Evaluate the metric.
        Args:
            b_buffer(torch.Tensor): embedded path. (B, S, C=2, H, W)
            ref(torch.Tensor): reference radiance. (B, C=2, H, W)
        """
        #b_buffer = self._tonemap_gamma(b_buffer)
        ref = self._tonemap_gamma(ref)
        
        if not torch.isfinite(b_buffer).all():
            raise RuntimeError("Infinite loss at train time.")
        if not torch.isfinite(ref).all():
            raise RuntimeError("Infinite loss at train time.")

        # intra-patch
        loss_p = self.intra_patch_dist(b_buffer, ref)

        # intra-batch
        if self.non_local:
            loss_b = self.intra_batch_dist(b_buffer, ref)
        else:
            loss_b = loss_p

        return loss_p + loss_b