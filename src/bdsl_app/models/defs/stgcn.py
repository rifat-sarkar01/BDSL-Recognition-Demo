"""ST-GCN model definitions — copied VERBATIM from the training notebook.

Source: F:\\BDSL\\kaggle\\bdsl_stage_a_v3_kaggle_fast_aligned.ipynb (cell 69fdf99d,
identical copies in bdsl_stage_a_v3_optuna_full.ipynb, bdsl_stage_a_v3_kaggle_fast.ipynb,
bdsl_stage_a_v3_kaggle.ipynb).  Do not edit: parity with training code is the whole point.

Used by both deployed models (plan D2):
  gcn_joint  -> SignGCN(in_ch=6,  widths tuned to (80,160,320))
  gcn_fused  -> SignGCN(in_ch=12, widths (64,128,256))
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ===== 4c. v3: ST-GCN on the 48-node skeleton graph (NEW code, not in the original script) =====
# Node order: 0-20 left hand, 21-41 right hand, 42 L-shoulder 43 R-shoulder 44 L-elbow 45 R-elbow 46 L-wrist 47 R-wrist
V_NODES = 48
HAND_PARENT = [0, 0, 1, 2, 3, 0, 5, 6, 7, 0, 9, 10, 11, 0, 13, 14, 15, 0, 17, 18, 19]
VEL_SCALE = 10.0  # defined in cell 3b of the same notebook


def _build_parent():
    parent = list(range(V_NODES))
    for off in (0, 21):
        for k in range(21):
            parent[off + k] = off + HAND_PARENT[k]
    parent[43] = 42
    parent[44] = 42
    parent[45] = 43
    parent[46] = 44
    parent[47] = 45
    parent[0] = 44
    parent[21] = 45                      # hand wrist hangs off the elbow (forearm bone)
    return parent


PARENT = _build_parent()
PARENT_IDX = torch.tensor(PARENT, dtype=torch.long)


def build_adjacency():
    A = np.zeros((V_NODES, V_NODES), dtype=np.float32)

    def link(i, j):
        A[i, j] = A[j, i] = 1.0

    for i, p in enumerate(PARENT):
        if i != p:
            link(i, p)
    for off in (0, 21):
        for i, j in ((5, 9), (9, 13), (13, 17)):
            link(off + i, off + j)       # palm
    link(46, 0)
    link(47, 21)                         # pose wrist <-> hand wrist
    d = A.sum(1)
    dinv = 1.0 / np.sqrt(np.maximum(d, 1.0))
    A1 = (dinv[:, None] * A * dinv[None, :]).astype(np.float32)
    return torch.from_numpy(np.stack([np.eye(V_NODES, dtype=np.float32), A1, A1 @ A1]))


GCN_A = build_adjacency()                # (K=3, V, V)


def to_nodes(x):
    B, T_, _ = x.shape
    return torch.cat(
        [x[:, :, 0:63].reshape(B, T_, 21, 3),
         x[:, :, 63:126].reshape(B, T_, 21, 3),
         x[:, :, 126:144].reshape(B, T_, 6, 3)], dim=2)


STREAM_CH = {"joint": 6, "bone": 3, "motion": 3, "fused": 12}


def stream_feats(x, lengths, stream):
    """(B,T,144) raw landmarks -> (B,T,48*C) stream features, C innermost."""
    B, T_, _ = x.shape
    P = to_nodes(x)
    valid = (P.abs().sum(-1, keepdim=True) > 0).to(P.dtype)   # all-zero node = missing hand
    par = PARENT_IDX.to(x.device)
    outs = []
    if stream in ("joint", "fused"):
        rel = torch.zeros_like(P)
        for off in (0, 21):
            h = P[:, :, off:off + 21]
            r = h - h[:, :, 0:1]
            size = r[:, :, 9].norm(dim=-1, keepdim=True)
            ok = (size > 1e-2).unsqueeze(-1)
            rel[:, :, off:off + 21] = torch.where(
                ok, r / size.unsqueeze(-1).clamp_min(1e-2), torch.zeros_like(r)).clamp(-5.0, 5.0)
        outs += [P, rel]
    if stream in ("bone", "fused"):
        outs.append((P - P[:, :, par]) * valid * valid[:, :, par])
    if stream in ("motion", "fused"):
        vel = torch.zeros_like(P)
        vel[:, 1:] = (P[:, 1:] - P[:, :-1]) * VEL_SCALE
        outs.append(vel)
    Fm = torch.cat(outs, dim=-1)
    mask = (torch.arange(T_, device=x.device)[None, :] < lengths[:, None]).view(B, T_, 1, 1)
    return (Fm * mask).reshape(B, T_, -1)


class STGCNBlock(nn.Module):
    def __init__(self, cin, cout, A, stride, dropout):
        super().__init__()
        self.K = A.shape[0]
        self.register_buffer("A", A.clone())
        self.B = nn.Parameter(torch.zeros_like(A))            # learnable (adaptive) adjacency offset
        self.gcn = nn.Conv2d(cin, cout * self.K, 1)
        self.bn1 = nn.BatchNorm2d(cout)
        self.tcn = nn.Sequential(nn.Conv2d(cout, cout, (9, 1), (stride, 1), (4, 0)),
                                 nn.BatchNorm2d(cout), nn.Dropout(dropout))
        if cin == cout and stride == 1:
            self.res = nn.Identity()
        else:
            self.res = nn.Sequential(nn.Conv2d(cin, cout, 1, (stride, 1)), nn.BatchNorm2d(cout))

    def forward(self, x):                                                   # x: (N,C,T,V)
        n, _, t, v = x.shape
        y = self.gcn(x).view(n, self.K, -1, t, v)
        y = torch.einsum("nkctv,kvw->nctw", y, self.A + self.B)
        y = F.relu(self.bn1(y))
        y = self.tcn(y)
        return F.relu(y + self.res(x))


class SignGCN(nn.Module):
    def __init__(self, in_ch, num_classes, A, widths=(64, 128, 256), dropout=0.2, head_dropout=0.3):
        super().__init__()
        self.in_ch = in_ch
        self.data_bn = nn.BatchNorm1d(in_ch * V_NODES)
        w1, w2, w3 = widths
        cfgs = [(in_ch, w1, 2), (w1, w1, 1), (w1, w2, 2), (w2, w2, 1), (w2, w3, 2), (w3, w3, 1)]
        self.blocks = nn.ModuleList([STGCNBlock(a, b, A, s, dropout) for a, b, s in cfgs])
        self.strides = [s for _, _, s in cfgs]
        self.head = nn.Sequential(nn.Dropout(head_dropout), nn.Linear(w3, num_classes))

    def forward(self, x, lengths):                                          # x: (N,T,V*C)
        n, t, _ = x.shape
        x = x.view(n, t, V_NODES, self.in_ch).permute(0, 2, 3, 1).reshape(n, V_NODES * self.in_ch, t)
        x = self.data_bn(x)
        x = x.view(n, V_NODES, self.in_ch, t).permute(0, 2, 3, 1).contiguous()   # (N,C,T,V)
        lens = lengths
        for blk, s in zip(self.blocks, self.strides):
            x = blk(x)
            if s > 1:
                lens = (lens + s - 1) // s
            m = torch.arange(x.shape[2], device=x.device)[None, :] < lens[:, None]
            x = x * m[:, None, :, None].to(x.dtype)
        pooled = x.float().sum(dim=(2, 3)) / (lens.clamp_min(1) * V_NODES).float()[:, None]
        return self.head(pooled)


def make_model(name, num_classes):
    """Training-notebook make_model, GCN branch only (non-GCN classes not shipped)."""
    if name.startswith("gcn_"):
        return SignGCN(STREAM_CH[name.split("_", 1)[1]], num_classes, GCN_A)
    raise ValueError(f"non-GCN model '{name}' is not part of bdsl_app.models.defs")


def tuned_widths(width_mult: float) -> tuple[int, int, int]:
    """Optuna width rule from bdsl_stage_a_v3_optuna_full.ipynb (applied_params)."""
    return tuple(int(round(c * width_mult / 8) * 8) for c in (64, 128, 256))


def make_tuned_model(name: str, num_classes: int, width_mult: float,
                     dropout: float, head_dropout: float) -> SignGCN:
    """Build a tuned-run model (widths/dropout from tuned_params.json)."""
    if not name.startswith("gcn_"):
        raise ValueError(f"non-GCN model '{name}' is not part of bdsl_app.models.defs")
    return SignGCN(STREAM_CH[name.split("_", 1)[1]], num_classes, GCN_A,
                   widths=tuned_widths(width_mult), dropout=dropout, head_dropout=head_dropout)
