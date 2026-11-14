"""Candidate-ranking model.

For every candidate object the model reads a short sequence of per-frame tokens
(hand keypoints and/or frozen RGB crop features, both expressed relative to
that candidate), summarises it with a small temporal encoder, optionally lets
the candidates attend to each other, and outputs one score per candidate.
With K = 1 the same network is the single-frame model.
"""
from __future__ import annotations

import torch
from torch import nn

from .data import BOX_DIM, kp_feature_dim

RGB_DIMS = {"resnet18": 512, "resnet50": 2048, "dinov2_vits14": 384}


class CandidateScorer(nn.Module):
    def __init__(self, modality: str, kp_dim: int = 2, rgb_dim: int = 512, hidden: int = 128, layers: int = 1,
                 temporal: str = "gru", dropout: float = 0.2, candidate_attention: bool = True, max_frames: int = 64):
        super().__init__()
        self.use_kp, self.use_rgb, self.temporal = "kp" in modality, "rgb" in modality, temporal
        in_dim = 0
        if self.use_kp:
            in_dim += kp_feature_dim(kp_dim)
        if self.use_rgb:
            self.hand_proj = nn.Sequential(nn.Dropout(dropout), nn.Linear(rgb_dim, hidden // 2), nn.ReLU())
            self.obj_proj = nn.Sequential(nn.Dropout(dropout), nn.Linear(rgb_dim, hidden // 2), nn.ReLU())
            in_dim += 2 * (hidden // 2) + BOX_DIM
        self.frame = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, hidden), nn.ReLU())
        if temporal == "gru":
            self.encoder = nn.GRU(hidden, hidden, num_layers=layers, batch_first=True,
                                  dropout=dropout if layers > 1 else 0.0)
        elif temporal == "transformer":
            self.pos = nn.Parameter(torch.zeros(max_frames, hidden))
            nn.init.normal_(self.pos, std=0.02)
            layer = nn.TransformerEncoderLayer(hidden, 4, 2 * hidden, dropout, batch_first=True, norm_first=True)
            self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        elif temporal != "mean":
            raise ValueError(f"unknown temporal encoder {temporal!r}")
        self.cand_attn = None
        if candidate_attention:
            self.cand_attn = nn.TransformerEncoderLayer(hidden, 4, 2 * hidden, dropout, batch_first=True, norm_first=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, batch: dict) -> torch.Tensor:
        """Returns candidate logits [B, N]; padded candidates are -inf."""
        mask = batch["mask"]
        parts = []
        if self.use_kp:
            parts.append(batch["kp"])
        if self.use_rgb:
            obj = self.obj_proj(batch["rgb_obj"])
            hand = self.hand_proj(batch["rgb_hand"])[:, :, None].expand(-1, -1, obj.shape[2], -1)
            parts += [hand, obj, batch["box"]]
        x = torch.cat(parts, dim=-1)  # [B, K, N, D]
        B, K, N, _ = x.shape
        x = self.frame(x).transpose(1, 2).reshape(B * N, K, -1)  # one sequence per candidate
        if self.temporal == "gru":
            x = self.encoder(x)[1][-1]
        elif self.temporal == "transformer":
            x = self.encoder(x + self.pos[-K:])[:, -1]
        else:
            x = x.mean(1)
        x = x.reshape(B, N, -1)
        if self.cand_attn is not None:
            x = self.cand_attn(x, src_key_padding_mask=~mask)
        return self.head(x).squeeze(-1).masked_fill(~mask, float("-inf"))


def build_model(cfg: dict) -> CandidateScorer:
    m = cfg["model"]
    return CandidateScorer(
        modality=m["modality"], kp_dim=m["kp_dim"], rgb_dim=RGB_DIMS[cfg["rgb"]["encoder"]], hidden=m["hidden"],
        layers=m["layers"], temporal=m["temporal"], dropout=m["dropout"], candidate_attention=m["candidate_attention"])
