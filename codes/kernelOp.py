import torch
import Kernel_op

permute = [0, 2, 3, 1]
permuteT = [0, 3, 1, 2]

class Cal_kernel_op_function(torch.autograd.Function):
    @staticmethod
    def forward(ctx, aff_b, aff_c, aff_f, k_size):
        weight = Kernel_op.cal_kernel_cc(
            aff_b.contiguous(),
            aff_c.contiguous(),
            aff_f.contiguous(),
            k_size)
        ctx.save_for_backward(
            aff_b.contiguous(),
            aff_c.contiguous(),
            aff_f.contiguous(),
            weight)
        ctx.k_size = k_size
        return weight

    @staticmethod
    def backward(ctx, grad_weight):
        (grad_b, grad_c, grad_f) = Kernel_op.cal_kernel_grad_cc(*ctx.saved_tensors, ctx.k_size, grad_weight.contiguous())
        return grad_b, grad_c, grad_f, None


class Kernel_filter_op_function(torch.autograd.Function):
    @staticmethod
    def forward(ctx, radiance, kernel):
        ret = Kernel_op.kernel_filter_cc(
            radiance.contiguous(),
            kernel.contiguous())
        ctx.save_for_backward(
            radiance.contiguous(),
            kernel.contiguous())
        return ret
    
    @staticmethod
    def backward(ctx, grad_output):
        (grad_radiance, grad_kernel) = Kernel_op.kernel_filter_grad_cc(*ctx.saved_tensors, grad_output.contiguous())
        return grad_radiance, grad_kernel


class Kernel_OP(torch.nn.Module):
    def __init__(self, k_size):
        super(Kernel_OP, self).__init__()
        self.k_size = k_size

    def cal_kernel(self, aff_b, aff_c, aff_f) -> torch.tensor :
        return Cal_kernel_op_function.apply(aff_b.permute(0,2,3,1),
                                            aff_c.permute(0,2,3,1),
                                            aff_f.permute(0,2,3,1),
                                            self.k_size).permute(0,3,1,2)
    
    @staticmethod
    def kernel_filter(radiance, weights) -> torch.tensor :
        return Kernel_filter_op_function.apply(radiance.permute(0,2,3,1), 
                                               weights.permute(0,2,3,1)).permute(0,3,1,2)