import math
import re
from functools import partial
from typing import Optional, Callable, Any
from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint
from einops import rearrange, repeat
from timm.layers import DropPath, trunc_normal_
import logging


# 定义损失
class FCLALoss(nn.Module):
    def __init__(self, temperature=1., group_face_halves=True):
        super().__init__()
        self.adapool = nn.AdaptiveAvgPool2d(1)
        self.temperature = temperature
        self.group_face_halves = group_face_halves
        self.logsoftmax = torch.nn.LogSoftmax(dim=1)

    def _calc_similarity_matrix(self, labels, amp=1.):
        # labels: [B, #AUs]
        B = labels.shape[0]
        intersection = torch.logical_and(labels.unsqueeze(1), labels.unsqueeze(0)) # [B, B, #AUs]
        union = torch.logical_or(labels.unsqueeze(1), labels.unsqueeze(0))
        similarity = torch.sum(intersection, dim=2) / torch.max(torch.sum(union, dim=2), torch.ones(B, B).to(labels.device)) # [B, B]

        return similarity * amp

    def _partitioned_similarity_matrix(self, mat, ratio=4):
        # [B, B] -> [4B, 4B]
        mat = mat.repeat_interleave(ratio, dim=0).repeat_interleave(ratio, dim=1)
        return mat

    def _split_and_flatten(self, x):
        B, H, W, C = x.shape
        _h, _w = math.ceil(H / 2), math.ceil(W / 2)
        x = x.permute(0, 3, 1, 2)

        top_left = self.adapool(x[:, :, :_h, :_w])
        top_right = self.adapool(x[:, :, :_h, -_w:])
        bottom_left = self.adapool(x[:, :, -_h:, :_w])
        bottom_right = self.adapool(x[:, :, -_h:, -_w:])

        return torch.stack([top_left, bottom_left, top_right, bottom_right], dim=1).flatten(3).squeeze(-1)

    def _calc_emotion_groups(self, emotion):
        B = emotion.shape[0]
        emotion = emotion.unsqueeze(1)
        return (emotion == emotion.t()).float().to(emotion.device)

    def forward(self, x, labels, emotion=None, use_emotion_labels=False, emotion_ratio=1.):
        B, H, W, C = x.shape
        # diag = torch.arange(2 * B).to(x.device)

        if not use_emotion_labels:
            au_similarity = self._calc_similarity_matrix(labels)
        else:
            au_similarity = self._calc_emotion_groups(emotion) # + 0.2 * self._calc_similarity_matrix(labels, amp=2.5)
            if emotion_ratio < 1.:
                au_similarity = emotion_ratio * au_similarity + (1 - emotion_ratio) * self._calc_similarity_matrix(labels, amp=2.5)

        regions_per_group = 2 if self.group_face_halves else 4
        au_similarity_partitioned = self._partitioned_similarity_matrix(
            au_similarity, ratio=regions_per_group,
        )
        au_similarity_partitioned.fill_diagonal_(0)

        x_split = self._split_and_flatten(x)

        _, D, _ = x_split.shape
        x_split = x_split.reshape(B * D, C)     # [4B, C]
        # x_top = x[0::2]
        # x_bottom = x[1::2]                      # [2B, C]

        dot_products = torch.matmul(x_split, x_split.transpose(0, 1)) / self.temperature # [4B, 4B]
        dot_products.fill_diagonal_(float('-inf'))
        # dot_products[diag, diag] = float('-inf')

        logexp = self.logsoftmax(dot_products) / C
        logexp.fill_diagonal_(0)
        if not self.group_face_halves:
            weighted = (au_similarity_partitioned * logexp).sum(dim=1)
            return -0.5 * (weighted / (1 + au_similarity_partitioned.sum(dim=1))).sum()
        # logexp = au_similarity * logexp
        logexp_odds = au_similarity_partitioned * logexp[1::2, 1::2]    # bottom part of faces
        logexp_evens = au_similarity_partitioned * logexp[::2, ::2]     # top part of faces

        loss_odds = -(logexp_odds.sum(dim=1) / (1 + au_similarity_partitioned.sum(dim=1))).sum()
        loss_evens = -(logexp_evens.sum(dim=1) / (1 + au_similarity_partitioned.sum(dim=1))).sum()

        return (loss_odds + loss_evens) * 0.5


"""PyTorch code for local scan and local reverse"""


def pad_tensor(x, w, H, W):
    if H % w == 0 and W % w == 0:
        return x, (H, W)
    B, C = x.shape[:2]
    if len(x.shape) == 3:
        x = x.view(B, C, H, W)

    Hg, Wg = math.ceil(H / w), math.ceil(W / w)
    newH, newW = Hg * w, Wg * w
    x = F.pad(x, (0, newW - W, 0, newH - H))

    # We can skip flattening x back to BCL as the next operation
    # is triton_local_reverse / triton_local_scan, which supports
    # both BCHW and BCL inputs
    # if len(ori_x.shape) == 3:
    #     x = x.flatten(2)

    return x, (newH, newW)

def _partition_grid(H, W, grid, column_first):
    """Return bounds in spatial order and the direction-specific traversal."""
    rows, cols = grid
    if not (1 <= rows <= H and 1 <= cols <= W):
        raise ValueError(f"Cannot partition a {H}x{W} map into {rows}x{cols} regions")
    bounds = [
        (i * H // rows, (i + 1) * H // rows, j * W // cols, (j + 1) * W // cols)
        for i in range(rows) for j in range(cols)
    ]
    order = ([i * cols + j for j in range(cols) for i in range(rows)]
             if column_first else range(rows * cols))
    return bounds, order


def hierarchical_local_scan(x, w=7, H=14, W=14, flip=False, column_first=False,
                            return_shape=False, grid=(2, 2)):
    """Window-scan each region, then optionally reverse the complete sequence."""
    bounds, order = _partition_grid(H, W, grid, column_first)
    parts = [
        local_scan_bchw(x[:, :, top:bottom, left:right], w, bottom-top, right-left,
                        column_first=column_first)
        for top, bottom, left, right in bounds
    ]
    sequence = torch.cat([parts[i] for i in order], dim=-1)
    if flip:
        sequence = sequence.flip([-1])
    if return_shape:
        # Lengths always use spatial (row-major) order, including for column scans.
        return sequence, tuple(part.shape[-1] for part in parts)
    return sequence


def hierarchical_reverse(x, w=7, H=14, W=14, flip=False, column_first=False,
                         lengths=None, grid=(2, 2)):
    """Undo partition traversal and crop the individual windows' padding."""
    bounds, order = _partition_grid(H, W, grid, column_first)
    if lengths is None:
        lengths = [math.ceil((b-t) / w) * math.ceil((r-l) / w) * w * w
                   for t, b, l, r in bounds]
    if flip:
        x = x.flip([-1])
    parts = [None] * len(bounds)
    for i, segment in zip(order, x.split([lengths[i] for i in order], dim=-1)):
        top, bottom, left, right = bounds[i]
        h, width = bottom-top, right-left
        region = local_reverse(segment, w, h, width, column_first=column_first)
        parts[i] = region.reshape(*x.shape[:2], h, width)
    cols = grid[1]
    rows = [torch.cat(parts[i:i+cols], dim=-1) for i in range(0, len(parts), cols)]
    return torch.cat(rows, dim=-2).flatten(2)


# 计算中层次分区边界
def overlapping_partition_bounds(H, W, column_first=False):
    """Four corner regions, each covering ceil(3H/4) x ceil(3W/4).

    Coordinates are (top, bottom, left, right), with exclusive end points.
    Ratios refer to the spatial feature map; no resizing is performed.
    """
    if H < 1 or W < 1:
        raise ValueError("Partition height and width must be positive")
    # 确定每一个Patch的大小，这里固定为整体图片的3/4
    region_h, region_w = (3 * H + 3) // 4, (3 * W + 3) // 4
    # 确定分区的坐标
    tl = (0, region_h, 0, region_w)
    tr = (0, region_h, W - region_w, W)
    bl = (H - region_h, H, 0, region_w)
    br = (H - region_h, H, W - region_w, W)
    return (tl, bl, tr, br) if column_first else (tl, tr, bl, br)

# 中层次扫描
def overlapping_local_scan(x, w=7, H=14, W=14, flip=False, column_first=False):
    """Scan four overlapping 3/4 x 3/4 regions into one [B, C, L] sequence.

    Each region uses the existing window scan, including window padding.
    Region traversal matches hierarchical_local_scan; flip reverses the
    entire concatenated sequence, rather than each region separately.
    """
    if w < 1:
        raise ValueError("Window size must be positive")
    if x.ndim != 4 or x.shape[-2:] != (H, W):
        raise ValueError("Expected a [B, C, H, W] feature map")
    # 计算不同区域坐标
    regions = overlapping_partition_bounds(H, W, column_first)
    sequences = []
    # 获取坐标，并对每一个区域进行扫描
    for top, bottom, left, right in regions:
        region = x[:, :, top:bottom, left:right]
        sequences.append(local_scan_bchw(
            region, w=w, H=bottom - top, W=right - left,
            column_first=column_first,
        ))
    # 将不同Partition的重新排列的序列拼起来
    sequence = torch.cat(sequences, dim=-1)
    return sequence.flip([-1]) if flip else sequence

# 中层次反扫描
def overlapping_local_reverse(x, w=7, H=14, W=14, flip=False, column_first=False):
    """Restore [B, C, L] to [B, C, H*W], averaging overlapping pixels.

    Undo each region's padding and window order before placing it back.
    Coverage normalization prevents multiply covered pixels from receiving
    a larger scale merely because of the partition geometry.
    """
    if w < 1:
        raise ValueError("Window size must be positive")
    if x.ndim != 3:
        raise ValueError("Expected a [B, C, L] scan sequence")
    regions = overlapping_partition_bounds(H, W, column_first)
    region_h = regions[0][1] - regions[0][0]
    region_w = regions[0][3] - regions[0][2]
    length = math.ceil(region_h / w) * math.ceil(region_w / w) * w * w
    if x.shape[-1] != 4 * length:
        raise ValueError(
            f"Expected scan length {4 * length}, got {x.shape[-1]}"
        )
    if flip:
        x = x.flip([-1])
    B, C, _ = x.shape
    restored = x.new_zeros((B, C, H, W))
    coverage = x.new_zeros((1, 1, H, W))
    for sequence, (top, bottom, left, right) in zip(x.split(length, dim=-1), regions):
        region = local_reverse(
            sequence, w=w, H=region_h, W=region_w,
            column_first=column_first,
        ).reshape(B, C, region_h, region_w)
        padding = (left, W - right, top, H - bottom)
        restored = restored + F.pad(region, padding)
        coverage[:, :, top:bottom, left:right] += 1
    return (restored / coverage).flatten(2)

# 高层次扫描
def global_local_scan(x, w=7, H=14, W=14, flip=False, column_first=False):
    """Scan the entire feature map as a single 1 x 1 partition.

    Keep the existing w x w window traversal inside this partition.
    No region cropping, resizing, or overlapping copies are introduced.
    Return [B, C, L], including padding to complete the boundary windows.
    """
    if H < 1 or W < 1 or w < 1:
        raise ValueError("Height, width, and window size must be positive")
    if x.ndim != 4 or x.shape[-2:] != (H, W):
        raise ValueError("Expected a [B, C, H, W] feature map")
    return local_scan_bchw(
        x, w=w, H=H, W=W, flip=flip, column_first=column_first,
    )

# 高层次反扫描
def global_local_reverse(x, w=7, H=14, W=14, flip=False, column_first=False):
    """Restore the single global partition to [B, C, H*W].

    Undo window traversal and remove padding. Each spatial position occurs
    once, so no region placement or overlap averaging is needed.
    """
    if H < 1 or W < 1 or w < 1:
        raise ValueError("Height, width, and window size must be positive")
    if x.ndim != 3:
        raise ValueError("Expected a [B, C, L] scan sequence")
    length = math.ceil(H / w) * math.ceil(W / w) * w * w
    if x.shape[-1] != length:
        raise ValueError(f"Expected scan length {length}, got {x.shape[-1]}")
    return local_reverse(
        x, w=w, H=H, W=W, flip=flip, column_first=column_first,
    )

# 对于一个Partition进行，专门接收三维序列输入的窗口【b,l,c】
def local_scan(x, w=7, H=14, W=14, flip=False, column_first=False):
    """Local windowed scan in LocalMamba
    Input:
        x: [B, L, C]
        H, W: original width and height before padding
        column_first: column-wise scan first (the additional direction in VMamba)
    Return: [B, C, L]
    """
    B, L, C = x.shape
    x = x.view(B, H, W, C)
    Hg, Wg = math.ceil(H / w), math.ceil(W / w)
    if H % w != 0 or W % w != 0:
        newH, newW = Hg * w, Wg * w
        x = F.pad(x, (0, 0, 0, newW - W, 0, newH - H))
    if column_first:
        x = x.view(B, Hg, w, Wg, w, C).permute(0, 5, 3, 1, 4, 2).reshape(B, C, -1)
    else:
        x = x.view(B, Hg, w, Wg, w, C).permute(0, 5, 1, 3, 2, 4).reshape(B, C, -1)
    if flip:
        x = x.flip([-1])
    return x

# 对于一个Partition进行，专门接收四维序列输入的窗口【b,l,h,w】
def local_scan_bchw(x, w=7, H=14, W=14, flip=False, column_first=False):
    """Local windowed scan in LocalMamba
    Input:
        x: [B, C, H, W]
        H, W: original width and height before padding
        column_first: column-wise scan first (the additional direction in VMamba)
    Return: [B, C, L]
    """
    B, C, _, _ = x.shape
    x = x.view(B, C, H, W)
    Hg, Wg = math.ceil(H / w), math.ceil(W / w)
    if H % w != 0 or W % w != 0:
        newH, newW = Hg * w, Wg * w
        x = F.pad(x, (0, newW - W, 0, newH - H))
    # 是否列优先
    if column_first:
        x = x.view(B, C, Hg, w, Wg, w).permute(0, 1, 4, 2, 5, 3).reshape(B, C, -1)
    else:
        x = x.view(B, C, Hg, w, Wg, w).permute(0, 1, 2, 4, 3, 5).reshape(B, C, -1)
    # 是否反转
    if flip:
        x = x.flip([-1])
    return x

# 对齐一个Partition
def local_reverse(x, w=7, H=14, W=14, flip=False, column_first=False):
    """Local windowed scan in LocalMamba
    Input:
        x: [B, C, L]
        H, W: original width and height before padding
        column_first: column-wise scan first (the additional direction in VMamba)
    Return: [B, C, L]
    """
    B, C, L = x.shape

    Hg, Wg = math.ceil(H / w), math.ceil(W / w)
    if flip:
        x = x.flip([-1])
    if H % w != 0 or W % w != 0:
        if column_first:
            x = x.view(B, C, Wg, Hg, w, w).permute(0, 1, 3, 5, 2, 4).reshape(B, C, Hg * w, Wg * w)
        else:
            x = x.view(B, C, Hg, Wg, w, w).permute(0, 1, 2, 4, 3, 5).reshape(B, C, Hg * w, Wg * w)
        x = x[:, :, :H, :W].reshape(B, C, -1)
    else:
        if column_first:
            x = x.view(B, C, Wg, Hg, w, w).permute(0, 1, 3, 5, 2, 4).reshape(B, C, L)
        else:
            x = x.view(B, C, Hg, Wg, w, w).permute(0, 1, 2, 4, 3, 5).reshape(B, C, L)
    return x

# MultiScanVssm(MultiScan) 主要用于scan
class MultiScan(nn.Module):

    ALL_CHOICES = ('h', 'h_flip', 'v', 'v_flip', 'w2', 'w2_flip', 'w7', 'w7_flip')

    def __init__(self, dim, choices=None, token_size=(14, 14)):
        super().__init__()
        self.token_size = token_size
        self.pps_grid = (2, 2)
        if choices is None:
            self.choices = MultiScan.ALL_CHOICES
            self.norms = nn.ModuleList([nn.LayerNorm(dim, elementwise_affine=False) for _ in self.choices])
            self.weights = nn.Parameter(1e-3 * torch.randn(len(self.choices), 1, 1, 1))
            self._iter = 0
            self.logger = logging.getLogger()
            self.search = True
        else:
            self.choices = choices
            self.search = False

    def forward(self, xs):
        """
        Input @xs: [[B, L, D], ...]
        """
        if self.search:
            weights = self.weights.softmax(0)
            xs = [norm(x) for norm, x in zip(self.norms, xs)]
            xs = torch.stack(xs) * weights
            x = xs.sum(0)
            if self._iter % 200 == 0:
                if torch.distributed.is_initialized() and torch.distributed.get_rank() == 0:
                    self.logger.info(str(weights.detach().view(-1).tolist()))
            self._iter += 1
        else:
            x = torch.stack(xs).sum(0)
        return x

    def multi_scan(self, x):
        """
        Input @x: shape [B, L, D]
        """
        xs = []
        for direction in self.choices:
            xs.append(self.scan(x, direction))
        return xs

    def multi_reverse(self, xs):
        new_xs = []
        for x, direction in zip(xs, self.choices):
            new_xs.append(self.reverse(x, direction))
        return new_xs

    def scan(self, x, direction='h'):
        """
        Input @x: shape [B, L, D] or [B, C, H, W]
        Return torch.Tensor: shape [B, D, L]
        rN: half-size partitions; oN: overlapping 3/4-size partitions;
        gN: one full-map partition. N is the window size within a partition.
        """
        H, W = self.token_size

        if direction.startswith(('o', 'g')):
            window = int(direction[1:].split('_')[0])
            if x.ndim == 3:
                x = x.transpose(1, 2).reshape(x.shape[0], x.shape[2], H, W)
            scan_fn = overlapping_local_scan if direction.startswith('o') else global_local_scan
            return scan_fn(
                x, w=window, H=H, W=W,
                flip=direction.endswith('flip'), column_first='column' in direction,
            )

        if len(x.shape) == 3:
            if direction == 'h':
                return x.transpose(-2, -1)
            elif direction == 'h_flip':
                return x.transpose(-2, -1).flip([-1])
            elif direction == 'v':
                return rearrange(x, 'b (h w) d -> b d (w h)', h=H, w=W)
            elif direction == 'v_flip':
                return rearrange(x, 'b (h w) d -> b d (w h)', h=H, w=W).flip([-1])
            elif direction.startswith('w'):
                K = int(direction[1:].split('_')[0])
                flip = direction.endswith('flip')
                column_first = 'column' in direction
                return local_scan(x, K, H, W, flip=flip, column_first=column_first)
                # return LocalScanTriton.apply(x.transpose(-2, -1), K, flip, H, W)
            else:
                raise RuntimeError(f'Direction {direction} not found.')
        elif len(x.shape) == 4:
            if direction == 'h':
                return x.flatten(2)
            elif direction == 'h_flip':
                return x.flatten(2).flip([-1])
            elif direction == 'v':
                return rearrange(x, 'b d h w -> b d (w h)', h=H, w=W)
            elif direction == 'v_flip':
                return rearrange(x, 'b d h w -> b d (w h)', h=H, w=W).flip([-1])
            elif direction.startswith('w'):
                K = int(direction[1:].split('_')[0])
                flip = direction.endswith('flip')
                column_first = 'column' in direction
                return local_scan_bchw(x, K, H, W, flip=flip, column_first=column_first)
                # return LocalScanTriton.apply(x, K, flip, H, W).flatten(2)
            elif direction.startswith('r'):
                K = int(direction[1:].split('_')[0])
                flip = direction.endswith('flip')
                column_first = 'column' in direction
                return hierarchical_local_scan(x, K, H, W, flip=flip, column_first=column_first, grid=self.pps_grid)
            else:
                raise RuntimeError(f'Direction {direction} not found.')
    # 反向扫描
    def reverse(self, x, direction='h'):
        """
        Input @x: shape [B, D, L]
        Return torch.Tensor: shape [B, D, L]
        """
        H, W = self.token_size
        if direction.startswith(('o', 'g')):
            window = int(direction[1:].split('_')[0])
            reverse_fn = overlapping_local_reverse if direction.startswith('o') else global_local_reverse
            return reverse_fn(
                x, w=window, H=H, W=W,
                flip=direction.endswith('flip'), column_first='column' in direction,
            )
        if direction == 'h':
            return x
        elif direction == 'h_flip':
            return x.flip([-1])
        elif direction == 'v':
            return rearrange(x, 'b d (h w) -> b d (w h)', h=H, w=W)
        elif direction == 'v_flip':
            return rearrange(x.flip([-1]), 'b d (h w) -> b d (w h)', h=H, w=W)
        elif direction.startswith('w'):
            K = int(direction[1:].split('_')[0])
            flip = direction.endswith('flip')
            column_first = 'column' in direction
            return local_reverse(x, K, H, W, flip=flip, column_first=column_first)
            # return LocalReverseTriton.apply(x, K, flip, H, W)
        elif direction.startswith('r'):
            K = int(direction[1:].split('_')[0])
            flip = direction.endswith('flip')
            column_first = 'column' in direction
            return hierarchical_reverse(x, K, H, W, flip=flip, column_first=column_first, grid=self.pps_grid)
        else:
            raise RuntimeError(f'Direction {direction} not found.')

    def __repr__(self):
        scans = ', '.join(self.choices)
        return super().__repr__().replace(self.__class__.__name__, f'{self.__class__.__name__}[{scans}]')

DropPath.__repr__ = lambda self: f"timm.DropPath({self.drop_prob})"

try:
    import selective_scan_cuda_core
    SSMODE = "sscore"
except ImportError:
    import selective_scan_cuda
    SSMODE = "mamba_ssm"


class SelectiveScan(torch.autograd.Function):

    @staticmethod
    @torch.cuda.amp.custom_fwd(cast_inputs=torch.float32)
    def forward(ctx, u, delta, A, B, C, D=None, delta_bias=None, delta_softplus=False, nrows=1):
        assert nrows in [1, 2, 3, 4], f"{nrows}" # 8+ is too slow to compile
        assert u.shape[1] % (B.shape[1] * nrows) == 0, f"{nrows}, {u.shape}, {B.shape}"
        ctx.delta_softplus = delta_softplus
        ctx.nrows = nrows
        # all in float
        if u.stride(-1) != 1:
            u = u.contiguous()
        if delta.stride(-1) != 1:
            delta = delta.contiguous()
        if D is not None:
            D = D.contiguous()
        if B.stride(-1) != 1:
            B = B.contiguous()
        if C.stride(-1) != 1:
            C = C.contiguous()
        if B.dim() == 3:
            B = B.unsqueeze(dim=1)
            ctx.squeeze_B = True
        if C.dim() == 3:
            C = C.unsqueeze(dim=1)
            ctx.squeeze_C = True

        if SSMODE == "mamba_ssm":
            out, x, *rest = selective_scan_cuda.fwd(u, delta, A, B, C, D, None, delta_bias, delta_softplus)
        else:
            out, x, *rest = selective_scan_cuda_core.fwd(u, delta, A, B, C, D, delta_bias, delta_softplus, nrows)

        ctx.save_for_backward(u, delta, A, B, C, D, delta_bias, x)
        return out

    @staticmethod
    @torch.cuda.amp.custom_bwd
    def backward(ctx, dout, *args):
        u, delta, A, B, C, D, delta_bias, x = ctx.saved_tensors
        if dout.stride(-1) != 1:
            dout = dout.contiguous()

        if SSMODE == "mamba_ssm":
            du, ddelta, dA, dB, dC, dD, ddelta_bias, *rest = selective_scan_cuda.bwd(
                u, delta, A, B, C, D, None, delta_bias, dout, x, None, None, ctx.delta_softplus,
                False  # option to recompute out_z, not used here
            )
        else:
            du, ddelta, dA, dB, dC, dD, ddelta_bias, *rest = selective_scan_cuda_core.bwd(
                u, delta, A, B, C, D, delta_bias, dout, x, ctx.delta_softplus, 1
                # u, delta, A, B, C, D, delta_bias, dout, x, ctx.delta_softplus, ctx.nrows,
            )
        dB = dB.squeeze(1) if getattr(ctx, "squeeze_B", False) else dB
        dC = dC.squeeze(1) if getattr(ctx, "squeeze_C", False) else dC
        return (du, ddelta, dA, dB, dC, dD, ddelta_bias, None, None)

"""
Local Mamba
"""
# ss2d->multi_selective_scan->scanning&merge
class MultiScanVSSM(MultiScan):

    ALL_CHOICES = MultiScan.ALL_CHOICES

    def __init__(self, dim, choices=None, pre_cross_alpha=0.2,past_cross_alpha=0.2,
                 scan_merge_mode="attention_sum", urs_mask_mode="sample"):
        if urs_mask_mode not in ("sample", "mean"):
            raise ValueError("urs_mask_mode must be sample or mean")
        self.urs_mask_mode = urs_mask_mode
        if scan_merge_mode not in ("attention_sum", "attention_mean"):
            raise ValueError("scan_merge_mode must be attention_sum or attention_mean")
        if scan_merge_mode == "attention_mean" and (choices is None or len(choices) != 4):
            raise ValueError("attention_mean scan merge requires four explicit scan directions")
        super().__init__(dim, choices=choices, token_size=None)
        self.scan_merge_mode = scan_merge_mode
        self.attn = BiAttn(dim)

        relation_dim = max(dim // 4, 16)
        # PWS 扫描后、Selective Scan 前使用的独立参数。
        self.pre_relation_encoder = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, relation_dim),
            nn.ReLU(),
            nn.Linear(relation_dim, relation_dim),
        )
        self.pre_relation_logit_scale = nn.Parameter(torch.zeros(()))
        self.pre_uncertainty_projection = nn.Linear(
            dim, relation_dim, bias=False
        )
        self.pre_uncertainty_mu = nn.Linear(
            2 * relation_dim, 1, bias=False
        )
        self.pre_uncertainty_sigma = nn.Linear(
            2 * relation_dim, 1, bias=False
        )
        self.last_pre_relation_matrix = None
        self.last_pre_uncertainty_mu = None
        self.last_pre_uncertainty_sigma = None
        self.last_pre_uncertainty_mask = None
        self.last_pre_relation_xs = None
        self.last_post_pre_relation_xs = None
        self.capture_pre_relation_xs = False
        self.capture_post_pre_relation_xs = False

        # Selective Scan 后、逆扫描对齐后使用的参数。
        self.relation_encoder = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, relation_dim),
            nn.ReLU(),
            nn.Linear(relation_dim, relation_dim),
        )
        self.relation_logit_scale = nn.Parameter(torch.zeros(()))
        self.last_relation_matrix = None
        self.last_aligned_xs = None
        # 是否捕捉处理后的序列
        self.capture_aligned_xs = False
        self.past_capture_aligned_xs = False
        self.pre_cross_alpha = float(pre_cross_alpha)
        self.past_cross_alpha = float(past_cross_alpha)

        # Parameters in Eq. (6): P, a_mu and a_sigma. Each aligned scan
        # sequence is treated as one node when constructing the K x K mask.
        uncertainty_dim = relation_dim
        self.uncertainty_projection = nn.Linear(
            dim, uncertainty_dim, bias=False
        )
        self.uncertainty_mu = nn.Linear(
            2 * uncertainty_dim, 1, bias=False
        )
        self.uncertainty_sigma = nn.Linear(
            2 * uncertainty_dim, 1, bias=False
        )
        self.last_uncertainty_mu = None
        self.last_uncertainty_sigma = None
        self.last_uncertainty_mask = None

    def align(self, xs):
        """Trim scan padding and restore every direction to [B,K,HW,D]."""
        xs = [xs[:, i, :, :length] for i, length in enumerate(self.scan_lengths)]
        xs = super().multi_reverse(xs)
        return torch.stack([x.transpose(-2, -1) for x in xs], dim=1)

    def merge(self, xs, past_relation=False, past_uncertainty=False):
        return self.merge_aligned(self.align(xs), past_relation, past_uncertainty)

    def merge_aligned(self, aligned_xs, past_relation=False, past_uncertainty=False,
                      shared_relation=None):
        # Inputs already include any direction-matched auxiliary features.
        # 仅在外部 test 流程显式开启时，缓存该 batch 的第一个样本。
        if self.capture_aligned_xs:
            self.last_aligned_xs = aligned_xs[:1].detach().float().cpu()
        if self.scan_merge_mode == "attention_mean":
            if past_relation or past_uncertainty:
                raise ValueError("attention_mean scan merge requires relation and uncertainty disabled")
            if aligned_xs.shape[1] != 4:
                raise ValueError("attention_mean scan merge requires four aligned sequences")
            if self.past_capture_aligned_xs:
                self.past_last_aligned_xs = aligned_xs[:1].detach().float().cpu()
            # Preserve BiAttn for each reverse-aligned [B,L,D] sequence,
            # then average the four directions without relation or masks.
            xs = [self.attn(x) for x in aligned_xs.unbind(dim=1)]
            return torch.stack(xs, dim=1).mean(dim=1)
        # relation_matrix 尚未存在，需要从 aligned_xs 取得 B、K、device 和 dtype。
        B, K = aligned_xs.shape[:2]
        # 初始化为单位矩阵
        relation_matrix = torch.eye(
            K,
            device=aligned_xs.device,
            dtype=aligned_xs.dtype,
        ).unsqueeze(0).expand(B, -1, -1)

        if past_relation:
            if shared_relation is None:
                relation_matrix = relation_mask(
                    aligned_xs, self.relation_encoder, self.relation_logit_scale,
                )
            else:
                relation_matrix = shared_relation.to(aligned_xs).expand(B, -1, -1)
            # 记录关联矩阵
            self.last_relation_matrix = relation_matrix.detach()

        if past_uncertainty:
            mask, mu, sigma = uncertainty_mask(
                aligned_xs,
                self.uncertainty_projection,
                self.uncertainty_mu,
                self.uncertainty_sigma,
                mean_only=self.urs_mask_mode == "mean",
            )
            self.last_uncertainty_mu = mu.detach()
            self.last_uncertainty_sigma = sigma.detach()
            self.last_uncertainty_mask = mask.detach()
            relation_matrix = relation_matrix * mask

        # # 行归一化
        # relation_weights = relation_matrix / relation_matrix.sum(
        #     dim=-1, keepdim=True
        # ).clamp_min(1e-6)
        # # 多个扫描序列加权融合
        # aligned_xs = torch.einsum(
        #     "bkj,bjld->bkld", relation_weights, aligned_xs
        # )
        # 残差融合
        identity = torch.eye(
            K, device=aligned_xs.device, dtype=aligned_xs.dtype
        ).unsqueeze(0)
        # 只保留非对角线元素，对角线元素清零
        cross_weights = relation_matrix * (1.0 - identity)
        # 非对角线元素归一化
        cross_weights = cross_weights / cross_weights.sum(
            dim=-1, keepdim=True
        ).clamp_min(1e-6)
        cross_xs = torch.einsum(
            "bkj,bjld->bkld",
            cross_weights,
            aligned_xs,
        )
        aligned_xs = aligned_xs + self.past_cross_alpha * cross_xs
        if self.past_capture_aligned_xs:
            self.past_last_aligned_xs = aligned_xs[:1].detach().float().cpu()
        # 加入注意力门控
        xs = [self.attn(x) for x in aligned_xs.unbind(dim=1)]
        x = super().forward(xs)
        return x
    # scan
    def multi_scan(self, x, pre_relation=False, pre_uncertainty=False):
        # x: [B, C, H, W]
        # return: [B, K, C, H * W]
        if self.scan_merge_mode == "attention_mean" and (pre_relation or pre_uncertainty):
            raise ValueError("attention_mean scan merge requires pre relation and uncertainty disabled")
        B, C, H, W = x.shape
        self.token_size = (H, W)
        # 调用父类的multi_scan方法，返回一个列表，每个元素是不同扫描方向的结果
        xs = super().multi_scan(x)  # [[B, C, H, W], ...] # 得到不同扫描策略对应的序列
        self.scan_lengths = [x.shape[2] for x in xs]
        max_length = max(self.scan_lengths)
        # 补零
        new_xs = []
        for x in xs:
            if x.shape[2] < max_length:
                x = F.pad(x, (0, max_length - x.shape[2]))
            new_xs.append(x)
        xs = torch.stack(new_xs, 1)  # [B, K, D, L]

        # PWS 完成后、进入 Selective Scan 前，在多个扫描序列之间
        if pre_relation or pre_uncertainty:
            scanned_xs = xs.transpose(-2, -1)  # [B, K, L, D]
            if self.capture_pre_relation_xs:
                self.last_pre_relation_xs = (
                    scanned_xs[:1].detach().float().cpu()
                )
            B, K = scanned_xs.shape[:2]
            relation_matrix = torch.eye(
                K,
                device=scanned_xs.device,
                dtype=scanned_xs.dtype,
            ).unsqueeze(0).expand(B, -1, -1)

            if pre_relation:
                relation_matrix = relation_mask(
                    scanned_xs,
                    self.pre_relation_encoder,
                    self.pre_relation_logit_scale,
                )
                self.last_pre_relation_matrix = relation_matrix.detach()

            if pre_uncertainty:
                mask, mu, sigma = uncertainty_mask(
                    scanned_xs,
                    self.pre_uncertainty_projection,
                    self.pre_uncertainty_mu,
                    self.pre_uncertainty_sigma,
                )
                self.last_pre_uncertainty_mu = mu.detach()
                self.last_pre_uncertainty_sigma = sigma.detach()
                self.last_pre_uncertainty_mask = mask.detach()
                relation_matrix = relation_matrix * mask

            identity = torch.eye(
                K,
                device=scanned_xs.device,
                dtype=scanned_xs.dtype,
            ).unsqueeze(0)
            cross_weights = relation_matrix * (1.0 - identity)
            cross_weights = cross_weights / cross_weights.sum(
                dim=-1, keepdim=True
            ).clamp_min(1e-6)
            cross_xs = torch.einsum(
                "bkj,bjld->bkld",
                cross_weights,
                scanned_xs,
            )
            scanned_xs = scanned_xs + self.pre_cross_alpha * cross_xs
            if self.capture_post_pre_relation_xs:
                self.last_post_pre_relation_xs = (
                    scanned_xs[:1].detach().float().cpu()
                )
            xs = scanned_xs.transpose(-2, -1).contiguous()

        return xs

    def __repr__(self):
        scans = ', '.join(self.choices)
        return super().__repr__().replace('MultiScanVSSM', f'MultiScanVSSM[{scans}]')


class BiAttn(nn.Module):
    def __init__(self, in_channels, act_ratio=0.125, act_fn=nn.GELU, gate_fn=nn.Sigmoid):
        super().__init__()
        reduce_channels = int(in_channels * act_ratio)
        self.norm = nn.LayerNorm(in_channels)
        self.global_reduce = nn.Linear(in_channels, reduce_channels)
        # self.local_reduce = nn.Linear(in_channels, reduce_channels)
        self.act_fn = act_fn()
        self.channel_select = nn.Linear(reduce_channels, in_channels)
        # self.spatial_select = nn.Linear(reduce_channels * 2, 1)
        self.gate_fn = gate_fn()

    def forward(self, x):
        ori_x = x
        x = self.norm(x)
        x_global = x.mean(1, keepdim=True)
        x_global = self.act_fn(self.global_reduce(x_global))
        # x_local = self.act_fn(self.local_reduce(x))

        c_attn = self.channel_select(x_global)
        c_attn = self.gate_fn(c_attn)  # [B, 1, C]
        # s_attn = self.spatial_select(torch.cat([x_local, x_global.expand(-1, x.shape[1], -1)], dim=-1))
        # s_attn = self.gate_fn(s_attn)  # [B, N, 1]

        attn = c_attn #* s_attn  # [B, N, C]
        out = ori_x * attn
        return out

# S6Blocks
def selective_scan_sequences(xs, x_proj_weight, x_proj_bias,
                             dt_projs_weight, dt_projs_bias, A_logs, Ds,
                             nrows=1, delta_softplus=True):
    """仅执行 S6：输入和输出均为 [B,K,D,L]，不负责扫描或融合。"""
    B = xs.shape[0]
    _, N = A_logs.shape
    K, D, R = dt_projs_weight.shape
    if nrows < 1:
        nrows = next(n for n in (4, 3, 2, 1) if D % n == 0)
    L = xs.shape[-1]
    x_dbl = torch.einsum("b k d l, k c d -> b k c l", xs, x_proj_weight) # l fixed

    if x_proj_bias is not None:
        x_dbl = x_dbl + x_proj_bias.view(1, K, -1, 1)
    dts, Bs, Cs = torch.split(x_dbl, [R, N, N], dim=2)
    dts = torch.einsum("b k r l, k d r -> b k d l", dts, dt_projs_weight)

    xs = xs.view(B, -1, L).to(torch.float)
    dts = dts.contiguous().view(B, -1, L).to(torch.float)
    As = -torch.exp(A_logs.to(torch.float)) # (k * c, d_state)
    Bs = Bs.contiguous().to(torch.float)
    Cs = Cs.contiguous().to(torch.float)
    Ds = Ds.to(torch.float) # (K * c)
    delta_bias = dt_projs_bias.view(-1).to(torch.float)

    # 经过扫描+状态更新后的序列，执行当前模块的S6-Blocks
    # ys是没有反向扫描的序列
    ys = SelectiveScan.apply(
        xs, dts, As, Bs, Cs, Ds, delta_bias, delta_softplus, nrows,
    ).view(B, K, -1, L)
    return ys

# ss2d->multi_selective_scan(PWS)
def multi_selective_scan(
    x: torch.Tensor=None,
    x_proj_weight: torch.Tensor=None,
    x_proj_bias: torch.Tensor=None,
    dt_projs_weight: torch.Tensor=None,
    dt_projs_bias: torch.Tensor=None,
    A_logs: torch.Tensor=None,
    Ds: torch.Tensor=None,
    pws_norm: torch.nn.Module=None,
    out_norm: torch.nn.Module=None,
    nrows = -1,
    delta_softplus = True,
    to_dtype=True,
    multi_scan=None,
    pre_uncertainty = False,
    pre_relation = False,
    past_uncertainty = False,
    past_relation = False,
    global_branch=None,
    global_scan_alpha=1.0,
    shared_relation=None,
):
    """PWS 扫描、S6、反扫描，加入辅助特征，再进行关系与不确定性交互。"""
    B, _, H, W = x.shape

    # PWS 扫描
    pws_sequences = multi_scan.multi_scan(
        x, pre_relation=pre_relation, pre_uncertainty=pre_uncertainty,
    )
    # 进入S6Blocks
    pws_outputs = selective_scan_sequences(
        pws_sequences, x_proj_weight, x_proj_bias,
        dt_projs_weight, dt_projs_bias, A_logs, Ds,
        nrows=nrows, delta_softplus=delta_softplus,
    )
    # pws_reversescan，multi_scan中保存着扫描信息
    pws_aligned = multi_scan.align(pws_outputs)
    if pws_norm is not None:
        pws_aligned = pws_norm(pws_aligned).to(x.dtype)
    else:
        pws_aligned = pws_aligned.to(x.dtype)

    # 全局分支独立完成扫描、S6、反扫描；双方读取相同输入。
    if global_branch is not None:
        # 经过反向对齐的全局特征(归一化后的)
        global_aligned = global_branch(x)
        # 避免二者形状不同
        if pws_aligned.shape != global_aligned.shape:
            raise ValueError("PWS and auxiliary aligned features must have identical shapes")
        debug = getattr(multi_scan, "fusion_debug", None)
        if debug is not None:
            print_fusion_features(pws_aligned, global_aligned, global_scan_alpha, debug)
        pws_aligned = pws_aligned + global_scan_alpha * global_aligned

    # 4. 补充后的四方向进入关系与 uncertainty 交互，再聚合。
    y = multi_scan.merge_aligned(
        pws_aligned, past_relation=past_relation, past_uncertainty=past_uncertainty,
        shared_relation=shared_relation,
    )
    y = out_norm(y).view(B, H, W, -1)
    return y.to(x.dtype) if to_dtype else y

def print_fusion_features(local, global_features, alpha, debug):
    """Inspect sample 0 only; zero slice limits request the complete sample."""
    tokens, channels = debug["tokens"], debug["channels"]
    print(f"[Fusion sample=0] {debug['context']} shape[K,L,D]={tuple(local.shape[1:])} alpha={alpha}", flush=True)
    local0 = local[0].detach().float()
    global0 = global_features[0].detach().float()
    for name, sample in (("PWS_before_add", local0),
                         ("global_before_add", global0),
                         ("alpha_times_global", alpha * global0)):
        stats = dict(mean=sample.mean().item(), std=sample.std(unbiased=False).item(),
                     min=sample.min().item(), max=sample.max().item())
        values = sample[:, :tokens or None, :channels or None].cpu().tolist()
        print(f"  {name}: stats={stats}; values[K,first_tokens,first_channels]={values}", flush=True)

def relation_mask(ys, relation_encoder, relation_logit_scale):
    """Generate a learned symmetric relation matrix for K aligned sequences.

    Args:
        ys: Aligned sequences with shape [B, K, L, D].
        relation_encoder: Shared learnable encoder for every sequence.
        relation_logit_scale: Learnable scalar controlling relation sharpness.

    Returns:
        A symmetric relation matrix with shape [B, K, K]. Every element
        ``relation_matrix[:, i, j]`` represents the learned association between
        scan sequence i and scan sequence j. Its diagonal is fixed to one.
    """
    embeddings = relation_encoder(ys).mean(dim=2)  # [B,K,L,D] -> [B,K,L,R] -> [B, K, R]
    embeddings = F.normalize(embeddings, p=2, dim=-1, eps=1e-6) # [B,K,R] -> [B,K,R] 进行归一化

    # The Gram construction E @ E^T guarantees symmetry.
    scale = relation_logit_scale.exp().clamp(max=100.0) #缩放指数，原始零向量，clamp限制最大值为100
    relation_logits = torch.matmul(
        embeddings, embeddings.transpose(-1, -2)
    ) * scale # 计算相似矩阵
    relation_matrix = torch.sigmoid(relation_logits) # 归一化
    # 创建单位矩阵
    identity = torch.eye(
        relation_matrix.shape[-1],
        device=relation_matrix.device,
        dtype =relation_matrix.dtype,
    ).unsqueeze(0) # 增加batch维度
    relation_matrix = relation_matrix * (1.0 - identity) + identity # 对角线元素强制设为1，其余元素保留
    return relation_matrix

def uncertainty_mask(
    ys,
    projection,
    mu_projection,
    sigma_projection,
    *,
    mean_only=False,
):
    node_features = ys.mean(dim=2)  # [B, K, D]
    projected = projection(node_features)  # [B, K, d_prime]

    K = projected.shape[1]
    # [B,K,D']->[B,K,K,D']
    # projected_i =
    # [
    #   [x0, x0, x0, x0],
    #   [x1, x1, x1, x1],
    #   [x2, x2, x2, x2]
    # ]
    # projected_j =
    # [
    # [x0, x1, x2, x3],
    # [x0, x1, x2, x3],
    # [x0, x1, x2, x3]
    # ]
    projected_i = projected.unsqueeze(2).expand(-1, -1, K, -1)
    projected_j = projected.unsqueeze(1).expand(-1, K, -1, -1)
    pair_features = torch.cat(
        [projected_i, projected_j], dim=-1
    )  # [B, K, K, 2*d_prime]
    mu = mu_projection(pair_features).squeeze(-1)  # [B, K, K]
    if mean_only:
        # The effective standard deviation is zero. Skip the scale head and RNG.
        return torch.sigmoid(mu), mu, torch.zeros_like(mu)
    sigma = F.softplus(
        sigma_projection(pair_features).squeeze(-1)
    ).clamp_min(1e-6)
    # 模拟采样
    epsilon = torch.randn_like(mu)
    z = mu + sigma * epsilon
    mask = torch.sigmoid(z)
    return mask, mu, sigma

class PatchMerging2D(nn.Module):
    def __init__(self, dim, out_dim=-1, norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim
        self.reduction = nn.Linear(4 * dim, (2 * dim) if out_dim < 0 else out_dim, bias=False)
        self.norm = norm_layer(4 * dim)

    @staticmethod
    def _patch_merging_pad(x: torch.Tensor):
        H, W, _ = x.shape[-3:]
        if (W % 2 != 0) or (H % 2 != 0):
            x = F.pad(x, (0, 0, 0, W % 2, 0, H % 2))
        x0 = x[..., 0::2, 0::2, :]  # ... H/2 W/2 C
        x1 = x[..., 1::2, 0::2, :]  # ... H/2 W/2 C
        x2 = x[..., 0::2, 1::2, :]  # ... H/2 W/2 C
        x3 = x[..., 1::2, 1::2, :]  # ... H/2 W/2 C
        x = torch.cat([x0, x1, x2, x3], -1)  # ... H/2 W/2 4*C
        return x

    def forward(self, x):
        x = self._patch_merging_pad(x)
        x = self.norm(x)
        x = self.reduction(x)

        return x

def scan_direction_indices(choices):
    """Map scan strategy names to R, C, RR, RC, preserving their order."""
    indices = []
    canonical = {'h': 0, 'v': 1, 'h_flip': 2, 'v_flip': 3}
    suffixes = {'': 0, '_column': 1, '_flip': 2, '_column_flip': 3}
    for choice in choices:
        if choice in canonical:
            indices.append(canonical[choice])
            continue
        match = re.fullmatch(r'[rwog]\d+(_column_flip|_column|_flip)?', choice)
        if match is None:
            raise ValueError(f'Cannot match global branch direction to {choice!r}')
        indices.append(suffixes[match[1] or ''])
    if not indices or len(set(indices)) != len(indices):
        raise ValueError('Global branch requires one to four distinct scan orientations')
    return tuple(indices)


# 全局扫描分支
class GlobalScanVSSM(MultiScan):
    """Auxiliary scans aligned to the primary branch's direction order."""
    #定义扫描策略
    def __init__(self, dim, window_size=0, scan_type="global", direction_indices=None,
                 matched_directions=None):
        if scan_type not in ("global", "window", "partitioned"):
            raise ValueError("scan_type must be global, window or partitioned")
        self.scan_type = scan_type
        if scan_type == "partitioned":
            if not matched_directions or any(d[0] not in "rw" for d in matched_directions):
                raise ValueError("A matching PWS branch requires primary partition or window directions")
            self.direction_indices = scan_direction_indices(matched_directions)
            super().__init__(dim, choices=tuple(matched_directions))
            return
        if scan_type == "window":
            if type(window_size) is not int or window_size <= 0:
                raise ValueError("window scans require a positive integer window_size")
            prefix = f'w{window_size}'
            choices = (prefix, prefix + '_column', prefix + '_flip', prefix + '_column_flip')
        else:
            choices = ('h', 'v', 'h_flip', 'v_flip')
        indices = tuple(range(4)) if direction_indices is None else tuple(direction_indices)
        if (not indices or len(set(indices)) != len(indices)
                or any(type(i) is not int or i not in range(4) for i in indices)):
            raise ValueError('direction_indices must contain distinct integers from 0 to 3')
        self.direction_indices = indices
        choices = tuple(choices[i] for i in indices)
        super().__init__(dim, choices=choices)

    def multi_scan(self, x, pre_relation=False, pre_uncertainty=False):
        self.token_size = x.shape[-2:]
        return torch.stack(super().multi_scan(x), dim=1)

    def reverse(self, x, direction='h'):
        # Column-major sequences have spatial layout [W,H], including when
        # H != W. Undo that layout before combining with row-major outputs.
        if direction in ('v', 'v_flip'):
            H, W = self.token_size
            if direction == 'v_flip':
                x = x.flip([-1])
            return rearrange(x, 'b d (w h) -> b d (h w)', h=H, w=W)
        return super().reverse(x, direction)

    def align(self, xs):
        aligned = super().multi_reverse(xs.unbind(dim=1))
        return torch.stack(aligned, dim=1).transpose(2, 3).contiguous()

    def merge(self, xs, past_relation=False, past_uncertainty=False):
        return self.align(xs).mean(dim=1)

class GlobalScanBranch(nn.Module):
    """Independent S6 parameters for the retained residual-path directions."""

    def __init__(self, dim, d_state, dt_rank, dt_min=0.001, dt_max=0.1,
                 dt_init='random', dt_scale=1.0, dt_init_floor=1e-4,
                 simple_init=False, window_size=0, scan_type="global", direction_indices=None,
                 matched_directions=None):
        super().__init__()
        self.multi_scan = GlobalScanVSSM(dim, window_size=window_size, scan_type=scan_type,
                                         direction_indices=direction_indices,
                                         matched_directions=matched_directions)
        self.out_norm = nn.LayerNorm(dim)
        k = len(self.multi_scan.choices)
        x_projs = [nn.Linear(dim, dt_rank + 2 * d_state, bias=False) for _ in range(k)]
        self.x_proj_weight = nn.Parameter(torch.stack([p.weight for p in x_projs]))
        dt_projs = [SS2D.dt_init(dt_rank, dim, dt_scale, dt_init, dt_min,
                                dt_max, dt_init_floor) for _ in range(k)]
        self.dt_projs_weight = nn.Parameter(torch.stack([p.weight for p in dt_projs]))
        self.dt_projs_bias = nn.Parameter(torch.stack([p.bias for p in dt_projs]))
        self.A_logs = SS2D.A_log_init(d_state, dim, copies=k, merge=True)
        self.Ds = SS2D.D_init(dim, copies=k, merge=True)
        if simple_init:
            self.Ds = nn.Parameter(torch.ones(k * dim))
            self.A_logs = nn.Parameter(torch.randn(k * dim, d_state))
            self.dt_projs_weight = nn.Parameter(torch.randn(k, dim, dt_rank))
            self.dt_projs_bias = nn.Parameter(torch.randn(k, dim))

    def forward(self, x):
        """全局/窗口扫描 → 独立 S6 → 反扫描 → 逐方向归一化。

        返回 [B,K,HW,D]，K 为保留方向数；不平均方向。
        """
        # 全局扫描
        sequences = self.multi_scan.multi_scan(x)
        # 经过 S6Blocks
        outputs = selective_scan_sequences(
            sequences, self.x_proj_weight, None,
            self.dt_projs_weight, self.dt_projs_bias, self.A_logs, self.Ds,
        )
        # reversescan
        aligned = self.multi_scan.align(outputs)
        # 返回归一化的序列
        return self.out_norm(aligned).to(x.dtype)

# vssm->vssblock->ss2d
class SS2D(nn.Module):
    def __init__(
        self,
        # basic dims ===========
        d_model=96,
        d_state=16,
        ssm_ratio=2.0,
        dt_rank="auto",
        act_layer=nn.SiLU,
        # dwconv ===============
        d_conv=3, # < 2 means no conv
        conv_bias=True,
        # ======================
        dropout=0.0,
        bias=False,
        # dt init ==============
        dt_min=0.001,
        dt_max=0.1,
        dt_init="random",
        dt_scale=1.0,
        dt_init_floor=1e-4,
        simple_init=False,
        directions=None,
        pre_relation=True,
        pre_uncertainty=True,
        pre_cross_alpha=0.2,
        past_relation=True,
        past_uncertainty=True,
        past_cross_alpha=0.2,
        global_scan_branch=False,
        global_scan_alpha=1.0,
        global_scan_type="global",
        global_scan_window_size=0,
        scan_merge_mode="attention_sum",
        pps_grid=(2, 2),
        urs_mask_mode="sample",
        **kwargs,
    ):
        factory_kwargs = {"device": None, "dtype": None}
        super().__init__()
        if scan_merge_mode == "attention_mean" and any(
            (pre_relation, pre_uncertainty, past_relation, past_uncertainty)
        ):
            raise ValueError("attention_mean scan merge requires all relation and uncertainty switches disabled")
        d_expand = int(ssm_ratio * d_model)
        d_inner = d_expand
        self.dt_rank = math.ceil(d_model / 16) if dt_rank == "auto" else dt_rank
        self.d_state = math.ceil(d_model / 6) if d_state == "auto" else d_state # 20240109
        self.d_conv = d_conv
        self.pre_relation = pre_relation
        self.pre_uncertainty = pre_uncertainty
        self.past_relation = past_relation
        self.past_uncertainty = past_uncertainty
        self.global_scan_alpha = float(global_scan_alpha)

        self.pws_norm = nn.LayerNorm(d_inner)
        self.out_norm = nn.LayerNorm(d_inner)

        self.K = len(MultiScanVSSM.ALL_CHOICES) if directions is None else len(directions)
        self.K2 = self.K

        # in proj =======================================
        self.in_proj = nn.Linear(d_model, d_expand * 2, bias=bias, **factory_kwargs)
        self.act: nn.Module = act_layer()

        # conv =======================================
        if self.d_conv > 1:
            self.conv2d = nn.Conv2d(
                in_channels=d_expand,
                out_channels=d_expand,
                groups=d_expand,
                bias=conv_bias,
                kernel_size=d_conv,
                padding=(d_conv - 1) // 2,
                **factory_kwargs,
            )

        # rank ratio =====================================
        self.ssm_low_rank = False
        if d_inner < d_expand:
            self.ssm_low_rank = True
            self.in_rank = nn.Conv2d(d_expand, d_inner, kernel_size=1, bias=False, **factory_kwargs)
            self.out_rank = nn.Linear(d_inner, d_expand, bias=False, **factory_kwargs)

        # x proj ============================
        self.x_proj = [
            nn.Linear(d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs)
            for _ in range(self.K)
        ]
        self.x_proj_weight = nn.Parameter(torch.stack([t.weight for t in self.x_proj], dim=0)) # (K, N, inner)
        del self.x_proj

        # dt proj ============================
        self.dt_projs = [
            self.dt_init(self.dt_rank, d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor, **factory_kwargs)
            for _ in range(self.K)
        ]
        self.dt_projs_weight = nn.Parameter(torch.stack([t.weight for t in self.dt_projs], dim=0)) # (K, inner, rank)
        self.dt_projs_bias = nn.Parameter(torch.stack([t.bias for t in self.dt_projs], dim=0)) # (K, inner)
        del self.dt_projs

        # A, D =======================================
        self.A_logs = self.A_log_init(self.d_state, d_inner, copies=self.K2, merge=True) # (K * D, N)
        self.Ds = self.D_init(d_inner, copies=self.K2, merge=True) # (K * D)

        # out proj =======================================
        self.out_proj = nn.Linear(d_expand, d_model, bias=bias, **factory_kwargs)
        self.dropout = nn.Dropout(dropout) if dropout > 0. else nn.Identity()

        # Local Mamba
        # # vssm->vssblock->ss2d->multiscanvssm
        self.multi_scan = MultiScanVSSM(
            d_expand,
            choices=directions,
            pre_cross_alpha=pre_cross_alpha,
            past_cross_alpha=past_cross_alpha,
            scan_merge_mode=scan_merge_mode,
            urs_mask_mode=urs_mask_mode,
        )

        if (not isinstance(pps_grid, (list, tuple)) or len(pps_grid) != 2
                or any(type(n) is not int or n < 1 for n in pps_grid)):
            raise ValueError("pps_grid must be a positive [rows, columns] pair")
        self.multi_scan.pps_grid = tuple(pps_grid)

        if simple_init:
            # simple init dt_projs, A_logs, Ds
            self.Ds = nn.Parameter(torch.ones((self.K2 * d_inner)))
            self.A_logs = nn.Parameter(torch.randn((self.K2 * d_inner, self.d_state))) # A == -A_logs.exp() < 0; # 0 < exp(A * dt) < 1
            self.dt_projs_weight = nn.Parameter(torch.randn((self.K, d_inner, self.dt_rank)))
            self.dt_projs_bias = nn.Parameter(torch.randn((self.K, d_inner)))

        # Build only when enabled, preserving the original parameter structure
        # and initialization when the option is absent/false.
        self.global_branch = GlobalScanBranch(
            d_inner, self.d_state, self.dt_rank,
            dt_min=dt_min, dt_max=dt_max, dt_init=dt_init,
            dt_scale=dt_scale, dt_init_floor=dt_init_floor,
            simple_init=simple_init, window_size=global_scan_window_size,
            scan_type=global_scan_type,
            direction_indices=scan_direction_indices(self.multi_scan.choices),
            matched_directions=self.multi_scan.choices,
        ) if global_scan_branch else None

    @staticmethod
    def dt_init(dt_rank, d_inner, dt_scale=1.0, dt_init="random", dt_min=0.001, dt_max=0.1, dt_init_floor=1e-4, **factory_kwargs):
        dt_proj = nn.Linear(dt_rank, d_inner, bias=True, **factory_kwargs)

        # Initialize special dt projection to preserve variance at initialization
        dt_init_std = dt_rank**-0.5 * dt_scale
        if dt_init == "constant":
            nn.init.constant_(dt_proj.weight, dt_init_std)
        elif dt_init == "random":
            nn.init.uniform_(dt_proj.weight, -dt_init_std, dt_init_std)
        else:
            raise NotImplementedError

        # Initialize dt bias so that F.softplus(dt_bias) is between dt_min and dt_max
        dt = torch.exp(
            torch.rand(d_inner, **factory_kwargs) * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        ).clamp(min=dt_init_floor)
        # Inverse of softplus: https://github.com/pytorch/pytorch/issues/72759
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            dt_proj.bias.copy_(inv_dt)
        # Our initialization would set all Linear.bias to zero, need to mark this one as _no_reinit
        # dt_proj.bias._no_reinit = True

        return dt_proj

    @staticmethod
    def A_log_init(d_state, d_inner, copies=-1, device=None, merge=True):
        # S4D real initialization
        A = repeat(
            torch.arange(1, d_state + 1, dtype=torch.float32, device=device),
            "n -> d n",
            d=d_inner,
        ).contiguous()
        A_log = torch.log(A)  # Keep A_log in fp32
        if copies > 0:
            A_log = repeat(A_log, "d n -> r d n", r=copies)
            if merge:
                A_log = A_log.flatten(0, 1)
        A_log = nn.Parameter(A_log)
        A_log._no_weight_decay = True
        return A_log

    @staticmethod
    def D_init(d_inner, copies=-1, device=None, merge=True):
        # D "skip" parameter
        D = torch.ones(d_inner, device=device)
        if copies > 0:
            D = repeat(D, "n1 -> r n1", r=copies)
            if merge:
                D = D.flatten(0, 1)
        D = nn.Parameter(D)  # Keep in fp32
        D._no_weight_decay = True
        return D

    def forward_core(self, x: torch.Tensor, nrows=-1, channel_first=False, shared_relation=None):
        nrows = 1
        if not channel_first:
            x = x.permute(0, 3, 1, 2).contiguous()
        if self.ssm_low_rank:
            x = self.in_rank(x)

        y = multi_selective_scan(
            x, self.x_proj_weight, None, self.dt_projs_weight, self.dt_projs_bias,
            self.A_logs, self.Ds, self.pws_norm, self.out_norm,
            nrows=nrows, delta_softplus=True, multi_scan=self.multi_scan,
            pre_relation=self.pre_relation,
            pre_uncertainty=self.pre_uncertainty,
            past_relation=self.past_relation,
            past_uncertainty=self.past_uncertainty,
            global_branch=self.global_branch,
            global_scan_alpha=self.global_scan_alpha,
            shared_relation=shared_relation,
        )

        if self.ssm_low_rank:
            y = self.out_rank(y)
        return y

    def forward(self, x: torch.Tensor, shared_relation=None):
        xz = self.in_proj(x)
        if self.d_conv > 1:
            x, z = xz.chunk(2, dim=-1) # (b, h, w, d)
            z = self.act(z)
            x = x.permute(0, 3, 1, 2).contiguous()
            x = self.act(self.conv2d(x)) # (b, d, h, w) #深度卷积之后，激活函数
        else:
            xz = self.act(xz)
            x, z = xz.chunk(2, dim=-1) # (b, h, w, d)
        y = self.forward_core(x, channel_first=(self.d_conv > 1), shared_relation=shared_relation)
        y = y * z
        out = self.dropout(self.out_proj(y))
        return out





class Permute(nn.Module):
    def __init__(self, *args):
        super().__init__()
        self.args = args

    def forward(self, x: torch.Tensor):
        return x.permute(*self.args)


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.,channels_first=False):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features

        Linear = partial(nn.Conv2d, kernel_size=1, padding=0) if channels_first else nn.Linear
        self.fc1 = Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class VSSBlock(nn.Module):
    def __init__(
        self,
        hidden_dim: int = 0,
        drop_path: float = 0,
        norm_layer: Callable[..., torch.nn.Module] = partial(nn.LayerNorm, eps=1e-6),
        # =============================
        ssm_d_state: int = 16,
        ssm_ratio=2.0,
        ssm_dt_rank: Any = "auto",
        ssm_act_layer=nn.SiLU,
        ssm_conv: int = 3,
        ssm_conv_bias=True,
        ssm_drop_rate: float = 0,
        ssm_simple_init=False,
        # =============================
        use_checkpoint: bool = False,
        directions=None,
        pre_relation=True,
        pre_uncertainty=True,
        pre_cross_alpha=0.2,
        past_relation=True,
        past_uncertainty=True,
        past_cross_alpha=0.2,
        global_scan_branch=False,
        global_scan_alpha=1.0,
        global_scan_type="global",
        global_scan_window_size=0,
        scan_merge_mode="attention_sum",
        pps_grid=(2, 2),
        urs_mask_mode="sample",
        **kwargs,
    ):
        super().__init__()
        self.use_checkpoint = use_checkpoint
        self.norm = norm_layer(hidden_dim)
        self.op = SS2D(
            d_model=hidden_dim,
            d_state=ssm_d_state,
            ssm_ratio=ssm_ratio,
            dt_rank=ssm_dt_rank,
            act_layer=ssm_act_layer,
            # ==========================
            d_conv=ssm_conv,
            conv_bias=ssm_conv_bias,
            # ==========================
            dropout=ssm_drop_rate,
            # bias=False,
            # ==========================
            # dt_min=0.001,
            # dt_max=0.1,
            # dt_init="random",
            # dt_scale="random",
            # dt_init_floor=1e-4,
            simple_init=ssm_simple_init,
            # ==========================
            directions=directions,
            pre_relation=pre_relation,
            pre_uncertainty=pre_uncertainty,
            pre_cross_alpha=pre_cross_alpha,
            past_relation=past_relation,
            past_uncertainty=past_uncertainty,
            past_cross_alpha=past_cross_alpha,
            scan_merge_mode=scan_merge_mode,
            pps_grid=pps_grid,
            urs_mask_mode=urs_mask_mode,
            global_scan_branch=global_scan_branch,
            global_scan_alpha=global_scan_alpha,
            global_scan_type=global_scan_type,
            global_scan_window_size=global_scan_window_size,
        )
        self.drop_path = DropPath(drop_path)

    def _forward(self, input: torch.Tensor, shared_relation=None):
        x = input + self.drop_path(self.op(self.norm(input), shared_relation=shared_relation))
        return x

    def forward(self, input: torch.Tensor, shared_relation=None):
        if self.use_checkpoint and self.training and torch.is_grad_enabled():
            return checkpoint.checkpoint(self._forward, input, shared_relation, use_reentrant=False)
        else:
            return self._forward(input, shared_relation)

# 网络 vssm -> vssblock -> ss2d
class VSSM(nn.Module):
    def __init__(
        self,
        patch_size=4,
        in_chans=3,
        num_classes=1000,
        depths=[2, 2, 9, 2],
        dims=[96, 192, 384, 768],
        # =========================
        ssm_d_state=16,
        ssm_ratio=2.0,
        ssm_dt_rank="auto",
        ssm_act_layer="silu",
        ssm_conv=3,
        ssm_conv_bias=True,
        ssm_drop_rate=0.0,
        ssm_simple_init=False,
        # =========================
        drop_path_rate=0.1,
        patch_norm=True,
        norm_layer="LN",
        use_checkpoint=False,
        directions=None,
        return_feats=True,
        hier_concat=False,
        symmetric_contrast_loss=False,
        cl_temperature=1.,
        fcal_group_face_halves=True,
        emotion_ratio=1.,
        pre_relation=True,
        pre_uncertainty=True,
        pre_cross_alpha=0.2,
        past_relation=True,
        shared_past_relation=False,
        past_uncertainty=True,
        past_cross_alpha=0.2,
        global_scan_branch=False,
        global_scan_alpha=1.0,
        global_scan_type="global",
        global_scan_window_size=0,
        scan_merge_mode="attention_sum",
        pps_grid=(2, 2),
        fcal_stage_weights=None,
        urs_mask_mode="sample",
        **kwargs,
    ):
        # 初始化
        super().__init__()
        self.num_classes = num_classes
        self.num_layers = len(depths)
        if urs_mask_mode == "mean" and not (past_relation and past_uncertainty):
            raise ValueError("Mean-only URS requires both past_relation and past_uncertainty")
        if shared_past_relation and (
            not past_relation or directions is None
            or any(scan_direction_indices(block) != (0, 1, 2, 3) for block in directions)
        ):
            raise ValueError("Shared relations require past_relation and four scans ordered R, C, RR, RC")
        self.shared_relation_logits = nn.Parameter(torch.zeros(4, 4)) if shared_past_relation else None
        if scan_merge_mode not in ("attention_sum", "attention_mean"):
            raise ValueError("scan_merge_mode must be attention_sum or attention_mean")
        if scan_merge_mode == "attention_mean" and any(
            (pre_relation, pre_uncertainty, past_relation, past_uncertainty)
        ):
            raise ValueError("attention_mean scan merge requires all relation and uncertainty switches disabled")
        if global_scan_type not in ("global", "window", "partitioned"):
            raise ValueError("global_scan_type must be global, window or partitioned")
        global_scan_window_sizes = [0] * self.num_layers
        if global_scan_type == "window":
            if isinstance(global_scan_window_size, (list, tuple)):
                if len(global_scan_window_size) != self.num_layers:
                    raise ValueError("global_scan_window_size must have one entry per stage")
                global_scan_window_sizes = list(global_scan_window_size)
            else:
                global_scan_window_sizes = [global_scan_window_size] * self.num_layers
            if any(type(w) is not int or w <= 0 for w in global_scan_window_sizes):
                raise ValueError("window scans require positive integer global_scan_window_size entries")
        # 如果维度只是一个整数，那么将其扩展成一个list
        if isinstance(dims, int):
            dims = [int(dims * 2 ** i_layer) for i_layer in range(self.num_layers)]
        self.num_features = dims[-1] # 保留最后一层的维度，用于最后的分类
        self.dims = dims
        self.return_feats = return_feats
        self.hier_concat = hier_concat
        self.symmetric_contrast_loss = symmetric_contrast_loss
        self.fcal_stage_weights = None
        if fcal_stage_weights is not None:
            if (not symmetric_contrast_loss or len(fcal_stage_weights) != self.num_layers
                    or any(not math.isfinite(v) or v < 0 for v in fcal_stage_weights)
                    or not any(fcal_stage_weights)):
                raise ValueError("FCAL requires one nonnegative weight per stage and a positive total")
            self.fcal_stage_weights = tuple(fcal_stage_weights)
        self.cl_temperature = cl_temperature
        self.emotion_ratio = emotion_ratio
        # 每一个block 对应一个dpr
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]  # stochastic depth decay rule
        # 定义对应字典
        _NORMLAYERS = dict(
            ln=nn.LayerNorm,
            bn=nn.BatchNorm2d,
        )
        _ACTLAYERS = dict(
            silu=nn.SiLU,
            gelu=nn.GELU,
            relu=nn.ReLU,
            sigmoid=nn.Sigmoid,
        )
        # 定义归一化层
        if norm_layer.lower() in ["ln"]:
            norm_layer: nn.Module = _NORMLAYERS[norm_layer.lower()]
        # 定义激活层
        if ssm_act_layer.lower() in ["silu", "gelu", "relu"]:
            ssm_act_layer: nn.Module = _ACTLAYERS[ssm_act_layer.lower()]
        # 定义patch embedding层
        self.patch_embed = nn.Sequential(
            nn.Conv2d(in_chans, dims[0], kernel_size=patch_size, stride=patch_size, bias=True),
            Permute(0, 2, 3, 1),
            (norm_layer(dims[0]) if patch_norm else nn.Identity()),
        )
        # 定义layers（当前为空）
        self.layers = nn.ModuleList()
        # 定义两种layers
        if self.hier_concat:
            self.global_layers = nn.ModuleList()
            self.vanilla_local_layers = nn.ModuleList()
        # 定义对比损失
        if self.symmetric_contrast_loss:
            self.scl = FCLALoss(temperature=cl_temperature, group_face_halves=fcal_group_face_halves)
        # 开始构建对应的层
        for i_layer in range(self.num_layers):
            # 当前层维度-> 下采样 -> hw减半 -> 通道数*4 -> 线性层 -> 下一层维度
            downsample = PatchMerging2D(
                self.dims[i_layer],
                self.dims[i_layer + 1],
                norm_layer=norm_layer,
            ) if (i_layer < self.num_layers - 1) else nn.Identity() # 恒等层
            # 构建当前层，makelayer函数会返回一个nn.Sequential, 因此会调用sequential的forward函数
            self.layers.append(self._make_layer(
                # 当前层的维度
                dim = self.dims[i_layer],
                # 取当前层所有block的dpr
                drop_path = dpr[sum(depths[:i_layer]):sum(depths[:i_layer + 1])],
                use_checkpoint=use_checkpoint,
                norm_layer=norm_layer,
                downsample=downsample,
                # ================= ssm对应参数
                ssm_d_state=ssm_d_state,
                ssm_ratio=ssm_ratio,
                ssm_dt_rank=ssm_dt_rank,
                ssm_act_layer=ssm_act_layer,
                ssm_conv=ssm_conv,
                ssm_conv_bias=ssm_conv_bias,
                ssm_drop_rate=ssm_drop_rate,
                ssm_simple_init=ssm_simple_init,
                # ================= 当前层所有block对应的direction
                directions=None if directions is None else directions[sum(depths[:i_layer]):sum(depths[:i_layer + 1])],
                pre_relation=pre_relation,
                pre_uncertainty=pre_uncertainty,
                pre_cross_alpha=pre_cross_alpha,
                past_relation=past_relation,
                past_uncertainty=past_uncertainty,
                past_cross_alpha=past_cross_alpha,
                global_scan_branch=global_scan_branch,
                global_scan_alpha=global_scan_alpha,
                global_scan_type=global_scan_type,
                global_scan_window_size=global_scan_window_sizes[i_layer],
                scan_merge_mode=scan_merge_mode,
                pps_grid=pps_grid,
                urs_mask_mode=urs_mask_mode,
            ))
            # 层次特征拼接当前不开启)
            if self.hier_concat:
                self.global_layers.append(self._make_layer(
                    dim = self.dims[i_layer],
                    drop_path = dpr[sum(depths[:i_layer]):sum(depths[:i_layer + 1])],
                    use_checkpoint=use_checkpoint,
                    norm_layer=norm_layer,
                    downsample=downsample,
                    # =================
                    ssm_d_state=ssm_d_state,
                    ssm_ratio=ssm_ratio,
                    ssm_dt_rank=ssm_dt_rank,
                    ssm_act_layer=ssm_act_layer,
                    ssm_conv=ssm_conv,
                    ssm_conv_bias=ssm_conv_bias,
                    ssm_drop_rate=ssm_drop_rate,
                    ssm_simple_init=ssm_simple_init,
                    # =================
                    directions=[['h', 'v', 'h_flip', 'v_flip']
                                for _ in range(depths[i_layer])], # 扫描策略：全局；扫描算子数量：当前层block数量；这里的for循环只是创建多个相同的扫描策略
                    pre_relation=pre_relation,
                    pre_uncertainty=pre_uncertainty,
                    pre_cross_alpha=pre_cross_alpha,
                    past_relation=past_relation,
                    past_uncertainty=past_uncertainty,
                    past_cross_alpha=past_cross_alpha,
                    global_scan_branch=global_scan_branch,
                    global_scan_alpha=global_scan_alpha,
                    global_scan_type=global_scan_type,
                    global_scan_window_size=global_scan_window_sizes[i_layer],
                    scan_merge_mode=scan_merge_mode,
                    urs_mask_mode=urs_mask_mode,
                ))
                # 首先取得常规的扫描策略
                local_directions = directions[sum(depths[:i_layer]):sum(depths[:i_layer + 1])]
                # 将当前层的扫描策略中的r替换为w，r代表PWS，w代表WS
                local_directions = [[dir.replace('r', 'w') for dir in layer_direction] for layer_direction in local_directions]
                print(local_directions)
                self.vanilla_local_layers.append(self._make_layer(
                    dim = self.dims[i_layer],
                    drop_path = dpr[sum(depths[:i_layer]):sum(depths[:i_layer + 1])],
                    use_checkpoint=use_checkpoint,
                    norm_layer=norm_layer,
                    downsample=downsample,
                    # =================
                    ssm_d_state=ssm_d_state,
                    ssm_ratio=ssm_ratio,
                    ssm_dt_rank=ssm_dt_rank,
                    ssm_act_layer=ssm_act_layer,
                    ssm_conv=ssm_conv,
                    ssm_conv_bias=ssm_conv_bias,
                    ssm_drop_rate=ssm_drop_rate,
                    ssm_simple_init=ssm_simple_init,
                    # =================
                    directions=local_directions,
                    pre_relation=pre_relation,
                    pre_uncertainty=pre_uncertainty,
                    pre_cross_alpha=pre_cross_alpha,
                    past_relation=past_relation,
                    past_uncertainty=past_uncertainty,
                    past_cross_alpha=past_cross_alpha,
                    global_scan_branch=global_scan_branch,
                    global_scan_alpha=global_scan_alpha,
                    global_scan_type=global_scan_type,
                    global_scan_window_size=global_scan_window_sizes[i_layer],
                    scan_merge_mode=scan_merge_mode,
                    urs_mask_mode=urs_mask_mode,
                ))
        # 最后的输出维度
        num_features = self.num_features * 3 if self.hier_concat else self.num_features
        # 定义分类器
        self.classifier = nn.Sequential(OrderedDict(
            norm=norm_layer(num_features), # B,H,W,C
            permute=Permute(0, 3, 1, 2),
            avgpool=nn.AdaptiveAvgPool2d(1),
            flatten=nn.Flatten(1),
            head=nn.Linear(num_features, num_classes),
        ))

        self.apply(self._init_weights)

    def _init_weights(self, m: nn.Module):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
            if m.weight is not None:
                nn.init.constant_(m.weight, 1.0)

    # used in building optimizer
    @torch.jit.ignore
    def no_weight_decay(self):
        return {}

    @staticmethod
    def _make_downsample(dim=96, out_dim=192, norm_layer=nn.LayerNorm):
        return nn.Sequential(
            Permute(0, 3, 1, 2),
            nn.Conv2d(dim, out_dim, kernel_size=2, stride=2),
            Permute(0, 2, 3, 1),
            norm_layer(out_dim),
        )

    @staticmethod
    def _make_layer( # 构建单层
        dim=96,
        drop_path=[0.1, 0.1],
        use_checkpoint=False,
        norm_layer=nn.LayerNorm,
        downsample=nn.Identity(),
        # ===========================
        ssm_d_state=16,
        ssm_ratio=2.0,
        ssm_dt_rank="auto",
        ssm_act_layer=nn.SiLU,
        ssm_conv=3,
        ssm_conv_bias=True,
        ssm_drop_rate=0.0,
        ssm_simple_init=False,
        # ===========================
        directions=None,
        pre_relation=True,
        pre_uncertainty=True,
        pre_cross_alpha=0.2,
        past_relation=True,
        past_uncertainty=True,
        past_cross_alpha=0.2,
        global_scan_branch=False,
        global_scan_alpha=1.0,
        global_scan_type="global",
        global_scan_window_size=0,
        scan_merge_mode="attention_sum",
        pps_grid=(2, 2),
        urs_mask_mode="sample",
        **kwargs,
    ):
        depth = len(drop_path)
        blocks = []
        for d in range(depth):
            blocks.append(VSSBlock(
                hidden_dim=dim,
                drop_path=drop_path[d],
                norm_layer=norm_layer,
                ssm_d_state=ssm_d_state,
                ssm_ratio=ssm_ratio,
                ssm_dt_rank=ssm_dt_rank,
                ssm_act_layer=ssm_act_layer,
                ssm_conv=ssm_conv,
                ssm_conv_bias=ssm_conv_bias,
                ssm_drop_rate=ssm_drop_rate,
                ssm_simple_init=ssm_simple_init,
                use_checkpoint=use_checkpoint,
                directions=directions[d] if directions is not None else None,
                pre_relation=pre_relation,
                pre_uncertainty=pre_uncertainty,
                pre_cross_alpha=pre_cross_alpha,
                past_relation=past_relation,
                past_uncertainty=past_uncertainty,
                past_cross_alpha=past_cross_alpha,
                scan_merge_mode=scan_merge_mode,
                pps_grid=pps_grid,
                urs_mask_mode=urs_mask_mode,
                global_scan_branch=global_scan_branch,
                global_scan_alpha=global_scan_alpha,
                global_scan_type=global_scan_type,
                global_scan_window_size=global_scan_window_size,
            ))
        # 返回一个打包好的层
        return nn.Sequential(OrderedDict(
            blocks=nn.Sequential(*blocks,),
            downsample=downsample,
        ))
    def _shared_relation_matrix(self):
        logits = self.shared_relation_logits
        if logits is None:
            return None
        symmetric = ((logits + logits.T) * 0.5).sigmoid()
        identity = torch.eye(4, device=logits.device, dtype=logits.dtype)
        return symmetric * (1 - identity) + identity

    @staticmethod
    def _forward_blocks(blocks, x, shared_relation):
        if shared_relation is None:
            return blocks(x)
        for block in blocks:
            x = block(x, shared_relation=shared_relation)
        return x

    def _forward_layer(self, layer, x, shared_relation):
        if shared_relation is None:
            return layer(x)
        return layer.downsample(self._forward_blocks(layer.blocks, x, shared_relation))

    # 定义前向传播函数，带有对比损失
    def _forward_cl(self, x: torch.Tensor, labels: torch.Tensor, emotion: torch.Tensor = None, use_emotion_labels=False):
        x = self.patch_embed(x)
        shared_relation = self._shared_relation_matrix()
        # 标签移到当前设备上
        if labels is not None:
            labels = labels.to(x.device)
        # 创建一个当前设备上的0值
        cl_loss = torch.tensor(0.).to(x.device)
        for i, layer in enumerate(self.layers):
            x = self._forward_layer(layer, x, shared_relation)
            if self.fcal_stage_weights is None:
                # Preserve the original coefficients and multiplication order.
                cl_loss += self.scl(x, labels, emotion, use_emotion_labels, self.emotion_ratio) * i * 0.1
            elif self.fcal_stage_weights[i] > 0:
                cl_loss += self.scl(x, labels, emotion, use_emotion_labels, self.emotion_ratio) * self.fcal_stage_weights[i]
        raw = x.view(x.shape[0], -1)
        x = self.classifier(x)
        if self.return_feats:
            return x, cl_loss, raw
        return x, cl_loss

    # 定义前向传播函数
    def forward(self, x: torch.Tensor, labels=None, emotion=None, use_emotion_labels=False, force_cl=True):
        # 计算对比损失的训练
        if self.symmetric_contrast_loss and self.training and force_cl:
            if not use_emotion_labels:
                # assert labels is not None
                return self._forward_cl(x, labels, False)
            else:
                assert emotion is not None
                return self._forward_cl(x, labels, emotion, True)
        # 无对比损失，不用与真实标签对比
        x = self.patch_embed(x)
        shared_relation = self._shared_relation_matrix()
        if self.hier_concat:
            x_l, x_g = x, x
        for layer in self.layers:
            x = self._forward_layer(layer, x, shared_relation)
        if self.hier_concat:
            for i in range(len(self.global_layers)):
                x_l = self._forward_layer(self.vanilla_local_layers[i], x_l, shared_relation)
                x_g = self._forward_layer(self.global_layers[i], x_g, shared_relation)
            x = torch.concat([x, x_l, x_g], dim=-1)
        raw = x.view(x.shape[0], -1)
        x = self.classifier(x)
        if self.return_feats:
            return x, raw
        return x
