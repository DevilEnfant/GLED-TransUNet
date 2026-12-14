import torch
from torch import nn
from torch.nn import functional as F


class RelativePosition(nn.Module):

    def __init__(self, c, size):
        super().__init__()
        self.size = size
        self.table = nn.Parameter(torch.empty(2 * size + 1, c))
        nn.init.trunc_normal_(self.table, std=0.02)

    def forward(self, h, w):
        q = torch.arange(h, device=self.table.device)
        k = torch.arange(w, device=self.table.device)
        ids = (k[None, :] - q[:, None]).clamp(-self.size, self.size) + self.size
        return self.table[ids].permute(2, 0, 1).unsqueeze(0)


class GMM(nn.Module):

    def __init__(self, c, h, w):
        super().__init__()
        if c % 4:
            raise ValueError('GMM requires channels multiple of four')
        self.h, self.w = (h, w)
        self.chunk = c // 4
        self.proj_h = nn.Conv2d(h * self.chunk, h * self.chunk, 3, padding=1, groups=self.chunk)
        self.proj_w = nn.Conv2d(w * self.chunk, w * self.chunk, 3, padding=1, groups=self.chunk)
        self.fuse_h = nn.Conv2d(c * 2, c, 1, bias=False)
        self.fuse_w = nn.Conv2d(c * 2, c, 1, bias=False)
        self.pos_h = RelativePosition(c, h)
        self.pos_w = RelativePosition(c, w)
        self.bn = nn.BatchNorm2d(c)

    def forward(self, x):
        n, c, h, w = x.shape
        t = c // self.chunk
        p_h = self.pos_h(h, w)
        p_w = self.pos_w(h, w)
        x_h = (x + p_h).reshape(n, t, self.chunk, h, w)
        x_h = x_h.permute(0, 1, 3, 2, 4).contiguous().reshape(n, t, h, self.chunk * w)
        x_h = self.proj_h(x_h.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        x_h = x_h.contiguous().reshape(n, t, h, self.chunk, w).permute(0, 1, 3, 2, 4).contiguous().reshape(n, c, h, w)
        x_h = F.gelu(self.bn(self.fuse_h(torch.cat((x_h, x), dim=1)))) + p_w
        x_w = x_h.reshape(n, t, h * self.chunk, w).permute(0, 2, 1, 3)
        x_w = self.proj_w(x_w).permute(0, 2, 1, 3).contiguous().reshape(n, c, h, w)
        return self.fuse_w(torch.cat((x, x_w), dim=1))


class LMM(nn.Module):

    def __init__(self, c):
        super().__init__()
        self.h = nn.Conv2d(c, c, (3, 7), padding=(1, 3), groups=c, bias=False)
        self.w = nn.Conv2d(c, c, (7, 3), padding=(3, 1), groups=c, bias=False)
        self.reweight = nn.Sequential(nn.Conv2d(c, c // 2, 1), nn.GELU(), nn.Conv2d(c // 2, c * 3, 1))

    def forward(self, x):
        a = self.h(x)
        b = self.w(x)
        n, c, _, _ = x.shape
        weights = F.silu(self.reweight(F.adaptive_avg_pool2d(a + b + x, 1)).reshape(n, 3, c, 1, 1))
        return a * weights[:, 0] + b * weights[:, 1] + x * weights[:, 2]


class GLFB(nn.Module):

    def __init__(self, c, grid):
        super().__init__()
        self.cnn_proj = nn.Conv2d(512, c, 1)
        self.gmm = GMM(c, grid, grid)
        self.lmm = LMM(c)
        self.pixel = nn.Conv2d(2 * c, c, 7, padding=3, groups=c)
        self.out = nn.Conv2d(c, c, 1)

    def forward(self, vit, cnn):
        y = self.cnn_proj(F.interpolate(cnn, size=vit.shape[-2:], mode='bilinear', align_corners=False))
        base = vit + y
        enhanced = self.lmm(self.gmm(base))
        alpha = torch.sigmoid(self.pixel(torch.stack((base, enhanced), dim=2).flatten(1, 2)))
        return self.out(base + alpha * vit + (1 - alpha) * y)
