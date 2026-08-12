from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv, GraphNorm


@dataclass
class GNNModelConfig:
    node_dim: int
    candidate_dim: int
    edge_dim: int
    num_roles: int
    hidden_dim: int = 256
    num_layers: int = 3
    num_heads: int = 4
    dropout: float = 0.2


class LayoutCandidateGNN(nn.Module):
    """
    Layout-aware multi-task GNN.

    Outputs:
      - contextual candidate logits for each OCR cell
      - OCR error probability
      - cell role logits

    The GNN does not hallucinate text. It selects a discrete candidate or the
    explicit __LLM__ candidate. The domain LLM is invoked only for that defer path.
    """

    def __init__(self, config: GNNModelConfig) -> None:
        super().__init__()
        self.config = config
        h = config.hidden_dim
        self.node_projection = nn.Sequential(
            nn.Linear(config.node_dim, h),
            nn.LayerNorm(h),
            nn.GELU(),
            nn.Dropout(config.dropout),
        )
        self.layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(config.num_layers):
            self.layers.append(
                GATv2Conv(
                    in_channels=h,
                    out_channels=h // config.num_heads,
                    heads=config.num_heads,
                    concat=True,
                    dropout=config.dropout,
                    edge_dim=config.edge_dim,
                    add_self_loops=True,
                )
            )
            self.norms.append(GraphNorm(h))

        self.error_head = nn.Sequential(nn.Linear(h, h // 2), nn.GELU(), nn.Dropout(config.dropout), nn.Linear(h // 2, 1))
        self.role_head = nn.Sequential(nn.Linear(h, h // 2), nn.GELU(), nn.Dropout(config.dropout), nn.Linear(h // 2, config.num_roles))
        self.candidate_projection = nn.Sequential(
            nn.Linear(config.candidate_dim, h),
            nn.LayerNorm(h),
            nn.GELU(),
        )
        self.candidate_pair = nn.Sequential(
            nn.Linear(h * 4, h),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(h, 1),
        )

    def forward(self, data: Any) -> dict[str, torch.Tensor]:
        x = self.node_projection(data.x)
        batch = getattr(data, "batch", None)
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        for conv, norm in zip(self.layers, self.norms):
            residual = x
            x = conv(x, data.edge_index, data.edge_attr)
            x = norm(x, batch)
            x = F.gelu(x)
            x = F.dropout(x, p=self.config.dropout, training=self.training)
            x = x + residual

        candidate = self.candidate_projection(data.candidate_x)
        node = x.unsqueeze(1).expand_as(candidate)
        pair = torch.cat([node, candidate, torch.abs(node - candidate), node * candidate], dim=-1)
        candidate_logits = self.candidate_pair(pair).squeeze(-1)
        candidate_logits = candidate_logits.masked_fill(~data.candidate_mask, torch.finfo(candidate_logits.dtype).min)
        return {
            "candidate_logits": candidate_logits,
            "error_logits": self.error_head(x).squeeze(-1),
            "role_logits": self.role_head(x),
            "node_state": x,
        }


def save_checkpoint(
    path: str,
    model: LayoutCandidateGNN,
    optimizer: torch.optim.Optimizer | None,
    epoch: int,
    metrics: dict[str, float],
    metadata: dict[str, Any],
) -> None:
    payload = {
        "model_version": 3,
        "model_config": asdict(model.config),
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict() if optimizer else None,
        "epoch": epoch,
        "metrics": metrics,
        "metadata": metadata,
    }
    torch.save(payload, path)


def load_checkpoint(path: str, device: str | torch.device = "cpu") -> tuple[LayoutCandidateGNN, dict[str, Any]]:
    payload = torch.load(path, map_location=device, weights_only=False)
    if not isinstance(payload, dict) or payload.get("model_version") != 3:
        raise ValueError("이 체크포인트는 mining_doc_ai_v3 GNN 형식이 아닙니다.")
    model = LayoutCandidateGNN(GNNModelConfig(**payload["model_config"]))
    model.load_state_dict(payload["model_state"])
    model.to(device).eval()
    return model, payload
