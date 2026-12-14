import math
import torch
from torch import nn
from torch.nn import functional as F


class DropPath(nn.Module):

    def __init__(self, p=0.1):
        super().__init__()
        self.p = p

    def forward(self, x):
        if not self.training or self.p == 0:
            return x
        keep = 1 - self.p
        return x * (torch.rand((x.shape[0],) + (1,) * (x.ndim - 1), device=x.device) < keep).to(x.dtype) / keep


class Conv(nn.Sequential):

    def __init__(self, cin, cout, k=1, act=True):
        super().__init__(nn.Conv2d(cin, cout, k, padding=k // 2, bias=False),
            nn.BatchNorm2d(cout),
            nn.SiLU() if act else nn.Identity())


class FeatureExtra(nn.Sequential):

    def __init__(self, c):
        super().__init__(Conv(c, 64, 1), Conv(64, 64, 3), Conv(64, c, 1, act=False))


class Scharr(nn.Module):

    def __init__(self, c):
        super().__init__()
        kx = torch.tensor([[-3.0, 0.0, 3.0], [-10.0, 0.0, 10.0], [-3.0, 0.0, 3.0]])
        ky = kx.t().contiguous()
        self.register_buffer('kx', kx[None, None].repeat(c, 1, 1, 1))
        self.register_buffer('ky', ky[None, None].repeat(c, 1, 1, 1))
        self.norm = nn.BatchNorm2d(c)
        self.extra = FeatureExtra(c)

    def forward(self, x):
        dx = F.conv2d(x, self.kx, padding=1, groups=x.shape[1])
        dy = F.conv2d(x, self.ky, padding=1, groups=x.shape[1])
        edge = self.norm(torch.sqrt(dx.square() + dy.square() + 1e-06))
        return self.extra(x + edge)


class Gaussian(nn.Module):

    def __init__(self, c, k=5, sigma=1.0):
        super().__init__()
        a = torch.arange(k, dtype=torch.float32) - (k - 1) / 2
        yy, xx = torch.meshgrid(a, a, indexing='ij')
        kernel = torch.exp(-(xx.square() + yy.square()) / (2 * sigma * sigma))
        kernel = kernel / kernel.sum()
        self.register_buffer('kernel', kernel[None, None].repeat(c, 1, 1, 1))
        self.norm = nn.BatchNorm2d(c)
        self.extra = FeatureExtra(c)

    def forward(self, x):
        y = F.conv2d(x, self.kernel, padding=self.kernel.shape[-1] // 2, groups=x.shape[1])
        return self.extra(x + F.silu(self.norm(y)))


class LFEA(nn.Module):

    def __init__(self, c):
        super().__init__()
        k = int(abs((math.log2(c) + 1) / 2))
        k = k if k % 2 else k + 1
        self.conv = Conv(c, c, 3)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.conv1d = nn.Conv1d(1, 1, k, padding=k // 2, bias=False)
        self.norm = nn.BatchNorm2d(c)

    def forward(self, x, edge):
        att = self.conv(x * edge + x)
        w = self.pool(att).squeeze(-1).transpose(1, 2)
        w = torch.sigmoid(self.conv1d(w).transpose(1, 2).unsqueeze(-1))
        return self.norm(x + att * w)


class LEG(nn.Module):

    def __init__(self, c, edge):
        super().__init__()
        self.edge = edge(c)
        self.lfea = LFEA(c)
        self.mlp = nn.Sequential(Conv(c, c * 2, 1), nn.Conv2d(c * 2, c, 1, bias=False))
        self.drop = DropPath(0.1)
        self.norm = nn.BatchNorm2d(c)

    def forward(self, x):
        return x + self.norm(self.drop(self.mlp(self.lfea(x, self.edge(x)))))
