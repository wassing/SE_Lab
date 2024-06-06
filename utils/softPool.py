import torch
import torch.nn.functional as F


def soft_pool2d(x, kernel_size=2, stride=None, force_inplace=False):
    if stride is None:
        stride = kernel_size
    # Get input sizes
    _, c, h, w = x.size()
    # Create per-element exponential value sum : Tensor [b x 1 x h x w]
    e_x = torch.sum(torch.exp(x), dim=1, keepdim=True)
    # Apply mask to input and pool and calculate the exponential sum
    # Tensor: [b x c x h x w] -> [b x c x h' x w']
    return F.avg_pool2d(x.mul(e_x), kernel_size, stride=stride).mul_(sum(kernel_size)).div_(
        F.avg_pool2d(e_x, kernel_size, stride=stride).mul_(sum(kernel_size)))
