"""Graded Field Similarity Adjustment (GFSA) graph construction."""
import math
import torch
from torch import nn
import torch.nn.functional as F


def pairwise_distance(x):
    """Compute squared Euclidean pairwise distances for x in shape [B, N, C]."""
    with torch.no_grad():
        dist = torch.matmul(x, x.transpose(2, 1))
        dist.mul_(-2.0)
        x_square = torch.sum(x * x, dim=-1, keepdim=True)
        dist.add_(x_square)
        dist.add_(x_square.transpose(2, 1))
        return dist


def part_pairwise_distance(x, start_idx=0, end_idx=1):
    """Compute partial squared Euclidean distances for memory efficient KNN."""
    with torch.no_grad():
        x_part = x[:, start_idx:end_idx]
        dist = torch.matmul(x_part, x.transpose(2, 1))
        dist.mul_(-2.0)
        x_square_part = torch.sum(x_part * x_part, dim=-1, keepdim=True)
        x_square = torch.sum(x * x, dim=-1, keepdim=True)
        dist.add_(x_square_part)
        dist.add_(x_square.transpose(2, 1))
        return dist


def xy_pairwise_distance(x, y):
    """Compute squared Euclidean distances between x [B, N, C] and y [B, M, C]."""
    with torch.no_grad():
        dist = torch.matmul(x, y.transpose(2, 1))
        dist.mul_(-2.0)
        x_square = torch.sum(x * x, dim=-1, keepdim=True)
        y_square = torch.sum(y * y, dim=-1, keepdim=True)
        dist.add_(x_square)
        dist.add_(y_square.transpose(2, 1))
        return dist


def _flatten_mag(mag):
    if mag is None:
        return None
    return mag.reshape(mag.shape[0], -1)


def _flatten_direction(direction):
    if direction is None:
        return None
    b = direction.shape[0]
    return F.normalize(direction.reshape(b, 2, -1), p=2.0, dim=1, eps=1e-6)


def _quantile_group(mag, num_groups=3):
    """Assign graded field strength groups by per-image quantiles."""
    if num_groups <= 1:
        return torch.zeros_like(mag, dtype=torch.long)
    quantiles = torch.linspace(
        1.0 / num_groups,
        (num_groups - 1.0) / num_groups,
        steps=num_groups - 1,
        device=mag.device,
        dtype=mag.dtype,
    )
    thresholds = torch.quantile(mag, quantiles, dim=1).transpose(0, 1)  # [B, G-1]
    group = torch.zeros_like(mag, dtype=torch.long)
    for t in thresholds.unbind(dim=1):
        group = group + mag.ge(t.unsqueeze(1)).long()
    return group


def _apply_gfsa_adjustment(
    dist,
    mag_x,
    direction_x,
    mag_y=None,
    direction_y=None,
    num_groups=3,
    lambda_dis=0.5,
    exclude_self=False,
    row_offset=0,
):
    """Apply GFSA group masking and local orientation based distance adjustment.

    The implementation follows the paper definition:
        B_ij = 1(q_i = q_j) 1(i != j)
        omega_ij = 1 + lambda_dis * (1 - v_i^T v_j)
        D_hat_ij = ||x_i - x_j||_2^2 * omega_ij for valid candidates.
    """
    if mag_x is None or direction_x is None:
        return dist

    mx = _flatten_mag(mag_x)
    vx = _flatten_direction(direction_x)
    my = _flatten_mag(mag_y) if mag_y is not None else mx
    vy = _flatten_direction(direction_y) if direction_y is not None else vx

    if mx is None or my is None or vx is None or vy is None:
        return dist
    if mx.shape[1] != dist.shape[1] or my.shape[1] != dist.shape[2]:
        return dist

    gx = _quantile_group(mx, num_groups=num_groups)
    gy = _quantile_group(my, num_groups=num_groups)
    candidate_mask = gx.unsqueeze(2).eq(gy.unsqueeze(1))

    if exclude_self:
        row_index = torch.arange(dist.shape[1], device=dist.device).view(1, -1, 1) + row_offset
        col_index = torch.arange(dist.shape[2], device=dist.device).view(1, 1, -1)
        candidate_mask = candidate_mask & row_index.ne(col_index)

    direction_similarity = torch.bmm(vx.transpose(1, 2), vy).clamp(-1.0, 1.0)
    direction_weight = 1.0 + lambda_dis * (1.0 - direction_similarity)
    dist = dist * direction_weight

    invalid_value = torch.finfo(dist.dtype).max / 4 if dist.dtype.is_floating_point else 1e9
    dist = dist.masked_fill(~candidate_mask, invalid_value)
    return dist


def dense_knn_matrix(x, k=16, relative_pos=None, mag=None, direction=None, num_groups=3, lambda_dis=0.5):
    """Build a dense KNN graph with optional GFSA neighbour selection."""
    with torch.no_grad():
        x = x.transpose(2, 1).squeeze(-1)
        batch_size, n_points, _ = x.shape
        n_part = 10000
        if n_points > n_part:
            nn_idx_list = []
            groups = math.ceil(n_points / n_part)
            mag_flat = _flatten_mag(mag) if mag is not None else None
            direction_flat = _flatten_direction(direction) if direction is not None else None
            for i in range(groups):
                start_idx = n_part * i
                end_idx = min(n_points, n_part * (i + 1))
                dist = part_pairwise_distance(x.detach(), start_idx, end_idx)
                if mag_flat is not None and direction_flat is not None:
                    dist = _apply_gfsa_adjustment(
                        dist,
                        mag_x=mag_flat[:, start_idx:end_idx],
                        direction_x=direction_flat[:, :, start_idx:end_idx],
                        mag_y=mag_flat,
                        direction_y=direction_flat,
                        num_groups=num_groups,
                        lambda_dis=lambda_dis,
                        exclude_self=True,
                        row_offset=start_idx,
                    )
                if relative_pos is not None:
                    dist.add_(relative_pos[:, start_idx:end_idx])
                _, nn_idx_part = torch.topk(-dist, k=k)
                nn_idx_list.append(nn_idx_part)
            nn_idx = torch.cat(nn_idx_list, dim=1)
        else:
            dist = pairwise_distance(x.detach())
            dist = _apply_gfsa_adjustment(
                dist,
                mag_x=mag,
                direction_x=direction,
                num_groups=num_groups,
                lambda_dis=lambda_dis,
                exclude_self=True,
            )
            if relative_pos is not None:
                dist.add_(relative_pos)
            _, nn_idx = torch.topk(-dist, k=k)

        center_idx = torch.arange(0, n_points, device=x.device).view(1, n_points, 1).expand(batch_size, n_points, k)
    return torch.stack((nn_idx, center_idx), dim=0)


def xy_dense_knn_matrix(
    x,
    y,
    k=16,
    relative_pos=None,
    mag=None,
    direction=None,
    mag_y=None,
    direction_y=None,
    num_groups=3,
    lambda_dis=0.5,
):
    """Build a dense KNN graph from x to a reduced candidate set y."""
    with torch.no_grad():
        x = x.transpose(2, 1).squeeze(-1)
        y = y.transpose(2, 1).squeeze(-1)
        batch_size, n_points, _ = x.shape
        dist = xy_pairwise_distance(x.detach(), y.detach())
        dist = _apply_gfsa_adjustment(
            dist,
            mag_x=mag,
            direction_x=direction,
            mag_y=mag_y,
            direction_y=direction_y,
            num_groups=num_groups,
            lambda_dis=lambda_dis,
            exclude_self=False,
        )
        if relative_pos is not None:
            dist.add_(relative_pos)
        _, nn_idx = torch.topk(-dist, k=k)
        center_idx = torch.arange(0, n_points, device=x.device).view(1, n_points, 1).expand(batch_size, n_points, k)
    return torch.stack((nn_idx, center_idx), dim=0)


class DenseDilated(nn.Module):
    """Select dilated neighbours from a dense neighbour list."""

    def __init__(self, k=9, dilation=1, stochastic=False, epsilon=0.0):
        super().__init__()
        self.dilation = dilation
        self.stochastic = stochastic
        self.epsilon = epsilon
        self.k = k

    def forward(self, edge_index):
        if self.stochastic:
            if torch.rand(1, device=edge_index.device) < self.epsilon and self.training:
                num = self.k * self.dilation
                randnum = torch.randperm(num, device=edge_index.device)[:self.k]
                edge_index = edge_index[:, :, :, randnum]
            else:
                edge_index = edge_index[:, :, :, ::self.dilation]
        else:
            edge_index = edge_index[:, :, :, ::self.dilation]
        return edge_index


class DenseDilatedKnnGraph(nn.Module):
    """Dense dilated KNN graph with GFSA neighbour selection."""

    def __init__(self, k=9, dilation=1, stochastic=False, epsilon=0.0, gfsa_groups=3, lambda_dis=0.5):
        super().__init__()
        self.dilation = dilation
        self.stochastic = stochastic
        self.epsilon = epsilon
        self.k = k
        self.gfsa_groups = gfsa_groups
        self.lambda_dis = lambda_dis
        self._dilated = DenseDilated(k, dilation, stochastic, epsilon)

    def forward(self, x, y=None, relative_pos=None, mag=None, direction=None, mag_y=None, direction_y=None):
        if y is not None:
            x = F.normalize(x, p=2.0, dim=1)
            y = F.normalize(y, p=2.0, dim=1)
            edge_index = xy_dense_knn_matrix(
                x,
                y,
                self.k * self.dilation,
                relative_pos,
                mag=mag,
                direction=direction,
                mag_y=mag_y,
                direction_y=direction_y,
                num_groups=self.gfsa_groups,
                lambda_dis=self.lambda_dis,
            )
        else:
            x = F.normalize(x, p=2.0, dim=1)
            edge_index = dense_knn_matrix(
                x,
                self.k * self.dilation,
                relative_pos,
                mag=mag,
                direction=direction,
                num_groups=self.gfsa_groups,
                lambda_dis=self.lambda_dis,
            )
        return self._dilated(edge_index)
