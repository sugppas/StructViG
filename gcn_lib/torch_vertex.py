"""Progressive Message Enhancer (PME) with progressive modulation."""
import torch
from torch import nn
import torch.nn.functional as F
import numpy as np
from .torch_nn import BasicConv, batched_index_select, act_layer
from .torch_edge import DenseDilatedKnnGraph
from .pos_embed import get_2d_relative_pos_embed
from timm.models.layers import DropPath


class MRConv2d(nn.Module):
    """Max-relative graph convolution."""

    def __init__(self, in_channels, out_channels, act='relu', norm=None, bias=True):
        super().__init__()
        self.nn = BasicConv([in_channels * 2, out_channels], act, norm, bias)

    def forward(self, x, edge_index, y=None):
        x_j = batched_index_select(y if y is not None else x, edge_index[0])
        x_i = x.expand(-1, -1, -1, edge_index.shape[-1])
        x_j_max, _ = torch.max(x_j - x_i, -1, keepdim=True)
        b, c, n, _ = x.shape
        x_cat = torch.cat([x.unsqueeze(2), x_j_max.unsqueeze(2)], dim=2).reshape(b, 2 * c, n, 1)
        return self.nn(x_cat)


class PMEConv2d(nn.Module):
    """Progressive Message Enhancer operator.

    Progressive modulation follows the paper stage schedule:
        stage 0: M + E + R with gate  (Stage 1 in the paper)
        stage 1: M + E with gate      (Stage 2 in the paper)
        stage 2: M only               (Stage 3 in the paper)
        stage 3: x + M feature mixing (Stage 4 in the paper)

    Input shape is [B, C, N, 1]. Neighbour features are gathered as
    [B, C, N, k]. The neighbourhood content statistic M_i is computed by
    averaging over selected neighbours, matching the paper definition.
    """

    def __init__(self, in_channels, out_channels, act='relu', norm=None, bias=True, stage=0, eps=1e-6):
        super().__init__()
        self.stage = stage
        self.eps = eps
        self.self_lin = nn.Conv2d(in_channels, out_channels, 1, bias=bias)
        self.msg_lin = nn.Conv2d(in_channels, out_channels, 1, bias=bias)
        self.act = act_layer(act)

        if self.stage <= 1:
            self.alpha = nn.Parameter(torch.zeros(1, in_channels, 1, 1))
            self.gamma = nn.Parameter(torch.ones(1, 1, 1, 1))
            self.gate_from_field = nn.Linear(1, 1)
        if self.stage == 0:
            self.beta = nn.Parameter(torch.zeros(1, in_channels, 1, 1))

    def _stage_mag(self, mag, batch_size, num_nodes, device, dtype):
        if mag is None:
            return torch.ones(batch_size, 1, num_nodes, 1, device=device, dtype=dtype)
        return mag.reshape(batch_size, 1, num_nodes, 1).to(device=device, dtype=dtype).clamp_min(self.eps)

    def forward(self, x, edge_index, mag=None):
        b, c, n, _ = x.shape
        idx = edge_index[0]
        x_j = batched_index_select(x, idx)

        # Neighbourhood content statistic: M_i = (1 / k_i) sum_{j in N(i)} x_j.
        M = x_j.mean(dim=-1, keepdim=True)

        if self.stage == 0:
            # Stage 1 in the paper: composite update with M + E + R.
            m_i = self._stage_mag(mag, b, n, x.device, x.dtype)
            E_ij = (x_j - x) / (self.gamma * m_i + self.eps)
            E = E_ij.mean(dim=-1, keepdim=True)

            x_norm = F.normalize(x, dim=1, eps=self.eps)
            x_j_norm = batched_index_select(x_norm, idx)
            R = (x_j_norm * x_norm).sum(dim=1, keepdim=True).mean(dim=-1, keepdim=True).expand(-1, c, -1, -1)

            H = M + self.alpha * (E * M) + self.beta * (R * M)
            gate = torch.sigmoid(self.gate_from_field(m_i.squeeze(-1).transpose(1, 2))).transpose(1, 2).unsqueeze(-1)
            out = (1.0 + gate) * self.self_lin(x) + self.msg_lin(H)

        elif self.stage == 1:
            # Stage 2 in the paper: transition update with M + E.
            m_i = self._stage_mag(mag, b, n, x.device, x.dtype)
            E_ij = (x_j - x) / (self.gamma * m_i + self.eps)
            E = E_ij.mean(dim=-1, keepdim=True)

            H = M + self.alpha * (E * M)
            gate = torch.sigmoid(self.gate_from_field(m_i.squeeze(-1).transpose(1, 2))).transpose(1, 2).unsqueeze(-1)
            out = (1.0 + gate) * self.self_lin(x) + self.msg_lin(H)

        elif self.stage == 2:
            # Stage 3 in the paper: neighbourhood aggregation with M.
            H = M
            out = self.self_lin(x) + self.msg_lin(H)

        else:
            # Stage 4 in the paper: center node and neighbour feature mixing, x + M.
            F_mix = x + M
            out = self.msg_lin(F_mix)

        return self.act(out)


class EdgeConv2d(nn.Module):
    """Edge convolution layer."""

    def __init__(self, in_channels, out_channels, act='relu', norm=None, bias=True):
        super().__init__()
        self.nn = BasicConv([in_channels * 2, out_channels], act, norm, bias)

    def forward(self, x, edge_index, y=None):
        k = edge_index.shape[-1]
        x_i = x.expand(-1, -1, -1, k)
        x_j = batched_index_select(y if y is not None else x, edge_index[0])
        max_value, _ = torch.max(self.nn(torch.cat([x_i, x_j - x_i], dim=1)), -1, keepdim=True)
        return max_value


class GraphSAGE(nn.Module):
    """GraphSAGE convolution."""

    def __init__(self, in_channels, out_channels, act='relu', norm=None, bias=True):
        super().__init__()
        self.nn1 = BasicConv([in_channels, in_channels], act, norm, bias)
        self.nn2 = BasicConv([in_channels * 2, out_channels], act, norm, bias)

    def forward(self, x, edge_index, y=None):
        x_j = batched_index_select(y if y is not None else x, edge_index[0])
        x_j, _ = torch.max(self.nn1(x_j), -1, keepdim=True)
        return self.nn2(torch.cat([x, x_j], dim=1))


class GINConv2d(nn.Module):
    """GIN convolution."""

    def __init__(self, in_channels, out_channels, act='relu', norm=None, bias=True):
        super().__init__()
        self.nn = BasicConv([in_channels, out_channels], act, norm, bias)
        self.eps = nn.Parameter(torch.tensor(0.0))

    def forward(self, x, edge_index, y=None):
        x_j = batched_index_select(y if y is not None else x, edge_index[0])
        x_j = torch.sum(x_j, -1, keepdim=True)
        return self.nn((1.0 + self.eps) * x + x_j)


class GraphConv2d(nn.Module):
    """Generic graph convolution wrapper."""

    def __init__(self, in_channels, out_channels, conv='edge', act='relu', norm=None, bias=True, stage=0):
        super().__init__()
        if conv == 'edge':
            self.gconv = EdgeConv2d(in_channels, out_channels, act, norm, bias)
        elif conv == 'mr':
            self.gconv = MRConv2d(in_channels, out_channels, act, norm, bias)
        elif conv.lower() == 'pme':
            self.gconv = PMEConv2d(in_channels, out_channels, act, norm, bias, stage=stage)
        elif conv == 'sage':
            self.gconv = GraphSAGE(in_channels, out_channels, act, norm, bias)
        elif conv == 'gin':
            self.gconv = GINConv2d(in_channels, out_channels, act, norm, bias)
        else:
            raise NotImplementedError(f'conv:{conv} is not supported')

    def forward(self, x, edge_index, y=None, mag=None):
        if isinstance(self.gconv, PMEConv2d):
            return self.gconv(x, edge_index, mag)
        return self.gconv(x, edge_index, y)


class DyGraphConv2d(GraphConv2d):
    """Dynamic graph convolution with GFSA graph construction."""

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size=9,
        dilation=1,
        conv='edge',
        act='relu',
        norm=None,
        bias=True,
        stochastic=False,
        epsilon=0.0,
        r=1,
        stage=0,
        gfsa_groups=3,
        lambda_dis=0.5,
    ):
        super().__init__(in_channels, out_channels, conv, act, norm, bias, stage=stage)
        self.k = kernel_size
        self.d = dilation
        self.r = r
        self.dilated_knn_graph = DenseDilatedKnnGraph(
            kernel_size,
            dilation,
            stochastic,
            epsilon,
            gfsa_groups=gfsa_groups,
            lambda_dis=lambda_dis,
        )

    def forward(self, x, relative_pos=None, mag=None, direction=None):
        b, c, h, w = x.shape
        y = None
        mag_y = None
        direction_y = None

        if self.r > 1:
            y = F.avg_pool2d(x, self.r, self.r).reshape(b, c, -1, 1).contiguous()
            if mag is not None:
                mag_y = F.avg_pool2d(mag, self.r, self.r)
            if direction is not None:
                direction_y = F.avg_pool2d(direction, self.r, self.r)
                direction_y = F.normalize(direction_y, p=2.0, dim=1, eps=1e-6)

        x = x.reshape(b, c, -1, 1).contiguous()
        edge_index = self.dilated_knn_graph(
            x,
            y,
            relative_pos,
            mag=mag,
            direction=direction,
            mag_y=mag_y,
            direction_y=direction_y,
        )
        x = super().forward(x, edge_index, y, mag)
        return x.reshape(b, -1, h, w).contiguous()


class Grapher(nn.Module):
    """Graph-based feature extractor block."""

    def __init__(
        self,
        in_channels,
        kernel_size=9,
        dilation=1,
        conv='edge',
        act='relu',
        norm=None,
        bias=True,
        stochastic=False,
        epsilon=0.0,
        r=1,
        n=196,
        drop_path=0.0,
        relative_pos=False,
        stage=0,
        groups=4,
        gfsa_groups=3,
        lambda_dis=0.5,
    ):
        super().__init__()
        self.channels = in_channels
        self.n = n
        self.r = r

        assert in_channels % groups == 0, f'in_channels={in_channels} must be divisible by groups={groups}'
        assert (in_channels * 2) % groups == 0, f'2*in_channels={in_channels * 2} must be divisible by groups={groups}'

        self.fc1 = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 1, groups=groups, bias=False),
            nn.BatchNorm2d(in_channels),
        )

        self.graph_conv = DyGraphConv2d(
            in_channels,
            in_channels * 2,
            kernel_size,
            dilation,
            conv,
            act,
            norm,
            bias,
            stochastic,
            epsilon,
            r,
            stage=stage,
            gfsa_groups=gfsa_groups,
            lambda_dis=lambda_dis,
        )

        self.fc2 = nn.Sequential(
            nn.Conv2d(in_channels * 2, in_channels, 1, groups=groups, bias=False),
            nn.BatchNorm2d(in_channels),
        )

        self.drop_path = DropPath(drop_path) if drop_path > 0 else nn.Identity()
        self.relative_pos = None
        if relative_pos:
            relative_pos_tensor = torch.from_numpy(np.float32(
                get_2d_relative_pos_embed(in_channels, int(n ** 0.5))
            )).unsqueeze(0).unsqueeze(1)
            relative_pos_tensor = F.interpolate(
                relative_pos_tensor,
                size=(n, n // (r * r)),
                mode='bicubic',
                align_corners=False,
            )
            self.relative_pos = nn.Parameter(-relative_pos_tensor.squeeze(1), requires_grad=False)

    def _get_relative_pos(self, relative_pos, h, w):
        if relative_pos is None or h * w == self.n:
            return relative_pos
        n_reduced = h * w // (self.r * self.r)
        return F.interpolate(relative_pos.unsqueeze(0), size=(h * w, n_reduced), mode='bicubic').squeeze(0)

    def forward(self, x, mag=None, direction=None):
        shortcut = x
        x = self.fc1(x)
        _, _, h, w = x.shape
        relative_pos = self._get_relative_pos(self.relative_pos, h, w)
        x = self.graph_conv(x, relative_pos, mag=mag, direction=direction)
        x = self.fc2(x)
        return self.drop_path(x) + shortcut
