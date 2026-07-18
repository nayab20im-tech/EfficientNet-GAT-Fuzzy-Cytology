from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


def build_region_nodes(feature_map: torch.Tensor) -> torch.Tensor:
    """Convert a feature map into TL, TR, BL, BR, and global graph nodes."""
    _, _, height, width = feature_map.shape
    half_h, half_w = height // 2, width // 2
    regions = [
        feature_map[:, :, :half_h, :half_w],
        feature_map[:, :, :half_h, half_w:],
        feature_map[:, :, half_h:, :half_w],
        feature_map[:, :, half_h:, half_w:],
        feature_map,
    ]
    pooled = [F.adaptive_avg_pool2d(region, 1).flatten(1) for region in regions]
    return torch.stack(pooled, dim=1)


class GraphAttentionLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.2, alpha: float = 0.2):
        super().__init__()
        self.projection = nn.Linear(in_dim, out_dim, bias=False)
        self.attention = nn.Linear(2 * out_dim, 1, bias=False)
        self.activation = nn.LeakyReLU(alpha)
        self.dropout = nn.Dropout(dropout)
        self.batch_norm = nn.BatchNorm1d(out_dim)

    def forward(self, node_features: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        batch_size, num_nodes, _ = node_features.shape
        projected = self.projection(node_features)
        left = projected.unsqueeze(2).expand(-1, -1, num_nodes, -1)
        right = projected.unsqueeze(1).expand(-1, num_nodes, -1, -1)
        pair_features = torch.cat([left, right], dim=-1)
        scores = self.activation(self.attention(pair_features).squeeze(-1))

        mask = adjacency.bool().unsqueeze(0).expand(batch_size, -1, -1)
        scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
        coefficients = self.dropout(F.softmax(scores, dim=-1))
        output = torch.bmm(coefficients, projected)
        output = self.batch_norm(output.reshape(batch_size * num_nodes, -1))
        output = F.elu(output).reshape(batch_size, num_nodes, -1)
        return self.dropout(output)


class FuzzyConfidenceDecisionHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale_confidence = nn.Parameter(torch.tensor(1.0))
        self.scale_separation = nn.Parameter(torch.tensor(1.0))

    def forward(self, logits: torch.Tensor):
        probabilities = F.softmax(logits, dim=1)
        top_two = torch.topk(probabilities, k=2, dim=1).values
        margin = (top_two[:, 0] - top_two[:, 1]).unsqueeze(1)
        separation_membership = torch.clamp(probabilities + margin, 0.0, 1.0)
        fuzzy_scores = (
            self.scale_confidence * probabilities
        ) * (
            self.scale_separation * separation_membership
        )
        prediction = fuzzy_scores.argmax(dim=1)
        return probabilities, separation_membership, fuzzy_scores, prediction


class EnhancedCNNGATFuzzyModel(nn.Module):
    def __init__(self, num_classes: int = 5, node_dim: int = 160, gat_dim: int = 160, pretrained: bool = True):
        super().__init__()
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        efficientnet = models.efficientnet_b0(weights=weights)
        self.backbone = efficientnet.features
        self.projection = nn.Conv2d(1280, node_dim, kernel_size=1)
        self.gat1 = GraphAttentionLayer(node_dim, gat_dim, dropout=0.2)
        self.gat2 = GraphAttentionLayer(gat_dim, gat_dim, dropout=0.2)
        self.classifier = nn.Sequential(
            nn.Linear(gat_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.35),
            nn.Linear(128, num_classes),
        )
        self.fuzzy_head = FuzzyConfidenceDecisionHead()

        adjacency = torch.tensor([
            [1, 1, 1, 0, 1],
            [1, 1, 0, 1, 1],
            [1, 0, 1, 1, 1],
            [0, 1, 1, 1, 1],
            [1, 1, 1, 1, 1],
        ], dtype=torch.float32)
        self.register_buffer("adjacency", adjacency)

    def forward(self, images: torch.Tensor) -> Dict[str, torch.Tensor]:
        feature_map = self.projection(self.backbone(images))
        nodes = build_region_nodes(feature_map)
        graph_features = self.gat2(self.gat1(nodes, self.adjacency), self.adjacency)
        logits = self.classifier(graph_features.mean(dim=1))
        probabilities, separation_membership, fuzzy_scores, prediction = self.fuzzy_head(logits)
        return {
            "logits": logits,
            "probabilities": probabilities,
            "separation_membership": separation_membership,
            "fuzzy_scores": fuzzy_scores,
            "prediction": prediction,
        }
