"""Candidate-ranking model.

For every candidate object the model reads a short sequence of per-frame tokens
(arm keypoints, hand keypoints and/or frozen RGB features, all expressed
relative to that candidate), summarises it with a small temporal encoder, optionally lets
the candidates attend to each other, and outputs one score per candidate.
With K = 1 the same network is the single-frame model. The `scene` modality
sees only the candidate boxes; it measures how much of the answer is given away
by the table layout before any person is observed.
"""
from __future__ import annotations

import torch
from torch import nn

from .data import ARM_DIM, BOX_DIM, SCENE_DIM, hand_feature_dim

RGB_DIMS = {"resnet18": 512, "resnet50": 2048, "dinov2_vits14": 384}


class CandidateScorer(nn.Module):
    def __init__(self, modality: str, hand_dim: int = 2, rgb_dim: int = 512, hidden: int = 128, layers: int = 1,
                 temporal: str = "gru", dropout: float = 0.2, candidate_attention: bool = True, max_frames: int = 64):
        super().__init__()
        parts = modality.split("+")
        if not parts or set(parts) - {"arm", "hand", "rgb", "scene"}:
            raise ValueError(f"modality must combine arm, hand, rgb and scene with '+', got {modality!r}")
        self.use_scene = "scene" in parts
        self.use_arm, self.use_hand, self.use_rgb, self.temporal = "arm" in parts, "hand" in parts, "rgb" in parts, temporal
        in_dim = SCENE_DIM if self.use_scene else 0
        if self.use_arm:
            in_dim += ARM_DIM
        if self.use_hand:
            in_dim += hand_feature_dim(hand_dim)
        if self.use_rgb:
            self.frame_proj = nn.Sequential(nn.Dropout(dropout), nn.Linear(rgb_dim, hidden // 2), nn.ReLU())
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
        parts = [batch["scene"]] if self.use_scene else []
        if self.use_arm:
            parts.append(batch["arm"])
        if self.use_hand:
            parts.append(batch["hand"])
        if self.use_rgb:
            obj = self.obj_proj(batch["rgb_obj"])
            whole = self.frame_proj(batch["rgb_frame"])[:, :, None].expand(-1, -1, obj.shape[2], -1)
            parts += [whole, obj, batch["box"]]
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
        modality=m["modality"], hand_dim=m["hand_dim"], rgb_dim=RGB_DIMS[cfg["rgb"]["encoder"]], hidden=m["hidden"],
        layers=m["layers"], temporal=m["temporal"], dropout=m["dropout"], candidate_attention=m["candidate_attention"])
